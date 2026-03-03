import os
import shutil
import socket
import subprocess
import time
from argparse import (
    REMAINDER,
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    Namespace,
    RawDescriptionHelpFormatter,
)
from io import TextIOWrapper
from pathlib import Path
from subprocess import Popen
from sys import stderr

from agent.translate import get_parser as translate_get_parser
from agent.translate import main as translate_main
from agent.utils import getLogger, redirectStream

logger = getLogger(__name__, is_main=True)


class VLLM:
    def __init__(
        self,
        first_port: int = 8000,
        last_port: int = 8100,
    ):
        self.first_port = first_port
        self.last_port = last_port
        self.process: Popen[bytes] | None = None
        self.log_fp: TextIOWrapper | None = None

    def is_available_port(self, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(("localhost", port)) != 0

    def get_available_port(self, first_port: int, last_port: int) -> int | None:
        for port in range(first_port, last_port + 1):
            if self.is_available_port(port):
                return port

        return None

    def start(
        self,
        model_id: str,
        vllm_args: list[str],
        port: int | None = None,
    ) -> str | None:
        host = "localhost"

        if port is None:
            port = self.get_available_port(self.first_port, self.last_port)
            if port is None:
                range = f"[{self.first_port}, {self.last_port}]"
                logger.critical(f"No available port found in {range}")
                return None

        base_url = f"http://localhost:{port}/v1"

        log_dir = Path("vllm_logs")
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"vllm_{int(time.time())}.log"
        log_fp = log_path.open("w")

        cmd = [
            "vllm",
            "serve",
            "--host",
            host,
            "--port",
            f"{port}",
            *vllm_args,
            model_id,
        ]

        logger.info(f"starting vllm on port {port}, logging to {log_path}")

        process = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # wait for vllm to connect
        while True:
            if process.poll() is not None:
                logger.critical("vllm terminated abruptly")
                log_fp.close()
                return None

            try:
                with socket.create_connection((host, port), timeout=1):
                    break

            except (TimeoutError, ConnectionRefusedError, OSError):
                logger.info(f"waiting for vllm to connect to {host}:{port}")
                time.sleep(10)

        logger.info("vllm is connected")

        self.process = process
        self.log_fp = log_fp
        return base_url

    def stop(self):
        logger.info("shutting down vllm")

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()

        if self.log_fp:
            self.log_fp.close()

        logger.info("vllm has shut down")


def copy_rust_project(source_dir, dest_dir):
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)

    if dest_path.exists():
        shutil.rmtree(dest_path, ignore_errors=True)

    shutil.copytree(
        source_path,
        dest_path,
        ignore=shutil.ignore_patterns("target"),
        dirs_exist_ok=True,
    )


def get_project_dir(
    source_project_dir: Path,
    postfix: str,
    model_id: str = "",
    infix: str = "",
) -> Path:
    if model_id:
        model_norm = model_id.replace("/", "--").replace(":", ".")
        model_part = f"_{model_norm}" if model_norm else ""
        return Path(f"{source_project_dir}{model_part}{infix}{postfix}")

    return Path(f"{source_project_dir}{infix}{postfix}")


class Translation:
    ignore_required_translate_pairs = [
        ("--project_dir", "none"),
        ("--res_dir", "none"),
        ("--agent_type", "openai"),
    ]

    def prepare_translate_args(partial_translate_args: list[str]) -> Namespace:
        new_args = list(partial_translate_args)

        for pair in Translation.ignore_required_translate_pairs:
            if pair[0] not in partial_translate_args:
                new_args.extend(pair)

        translate_parser = translate_get_parser()
        return translate_parser.parse_args(new_args)

    def run_single(translate_args: Namespace):
        project_dir = translate_args.project_dir
        res_dir = project_dir / "llm"
        res_dir.mkdir(parents=True, exist_ok=True)
        translate_args.res_dir = str(res_dir)

        out_log = res_dir / "log.out"
        err_log = res_dir / "log.err"

        try:
            with (
                out_log.open("w") as out_fp,
                err_log.open("w") as err_fp,
                redirectStream(out_fp, err_fp),
            ):
                translate_main(translate_args)

        except Exception as e:
            logger.error(f"Exception during translation of {project_dir}", exc_info=e)

    def run(args: Namespace, translate_args: Namespace):
        model_id = translate_args.model_id
        vllm = None

        if args.agent_host == "local_openai":
            if "--tool-call-parser" not in args.vllm_args:
                logger.critical(
                    "required for local_openai: --vllm_args --tool-call-parser <name>"
                )
                return

            vllm = VLLM()
            all_vllm_args = args.default_vllm_args + args.vllm_args
            base_url = vllm.start(model_id, all_vllm_args)
            if not base_url:
                return

            translate_args.agent_type = "openai"
            translate_args.base_url = base_url
            translate_args.api_key = "None"

        elif args.agent_host == "remote_openai":
            translate_args.agent_type = "openai"

        else:
            logger.critical(f"Unknown agent_host: {args.agent_host}")
            return

        for source_project_dir in args.source_project_dirs:
            source_project_dir = Path(source_project_dir).resolve()
            project_dir = get_project_dir(
                source_project_dir,
                args.postfix,
                model_id,
            ).resolve()
            translate_args.project_dir = project_dir

            try:
                copy_rust_project(source_project_dir, project_dir)
                logger.info(f"Processing {source_project_dir} -> {project_dir}")

                Translation.run_single(translate_args)

                Unsafety.run_single(translate_args.project_dir)
                Idiomaticity.run_single(translate_args.project_dir)
                Tests.run_single(translate_args.project_dir)

            except Exception as e:
                logger.error(f"Exception processing {project_dir}", exc_info=e)

        if vllm:
            vllm.stop()


class Unsafety:
    def run_single(project_dir: Path):
        out_file = project_dir / "results/unsafety.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with out_file.open("w+") as fp:
            subprocess.run(
                ["measure_unsafety", str(project_dir)],
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=True,
            )
            print(out_file.read_text(), file=stderr)

    def run(project_dirs: list[Path]):
        for project_dir in project_dirs:
            Unsafety.run_single(project_dir)


class Idiomaticity:
    def run_single(project_dir: Path):
        out_file = project_dir / "results/idiomaticity.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            [
                "measure_idiomaticity",
                "--include_ccc",
                "--output",
                str(out_file),
                str(project_dir),
            ],
            check=True,
        )

    def run(project_dirs: list[Path]):
        for project_dir in project_dirs:
            Idiomaticity.run_single(project_dir)


class Tests:
    def run_single(project_dir: Path):
        tests_xml = project_dir / "results/tests.xml"
        tests_xml.parent.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            ["run_tests", str(project_dir), str(tests_xml), "--verbose"],
            check=True,
        )

    def run(project_dirs: list[Path]):
        for project_dir in project_dirs:
            Tests.run_single(project_dir)


class ClippyFix:
    def run_single(source_project_dir: Path, postfix: str):
        source_project_dir = Path(source_project_dir)
        project_dir = get_project_dir(
            source_project_dir=source_project_dir,
            postfix=postfix,
            infix="_clippy_fix",
        )
        copy_rust_project(source_project_dir, project_dir)

        logger.info(f"Running clippy --fix in {project_dir}")

        while True:
            cmd = [
                "cargo",
                "clippy",
                "--fix",
                "--allow-no-vcs",
                "--allow-dirty",
                "--manifest-path",
                str(project_dir / "Cargo.toml"),
            ]

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            if process.stdout is None:
                break

                run_again = False
                search_str = "run `cargo clippy --fix"

                while True:
                    line = process.stdout.readline()
                    if not line and process.poll() is not None:
                        break

                    if line:
                        logger.info(line)
                        if search_str in line:
                            run_again = True

                if not run_again:
                    break

                logger.info("Running nested clippy --fix")

    def run(source_project_dirs: list[Path], postfix: str):
        for source_project_dir in source_project_dirs:
            ClippyFix.run_single(source_project_dir, postfix)


def get_parser() -> ArgumentParser:
    # base parser with common arguments
    base_parser = ArgumentParser(add_help=False)
    base_parser.add_argument(
        "source_project_dirs",
        type=Path,
        nargs="+",
        help="space-separated paths to source project directories",
    )

    # main parser
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # translation

    agent_translate_help = translate_get_parser().format_help()
    header, *rest = agent_translate_help.splitlines()[2:]
    aside_args = ", ".join([p[0] for p in Translation.ignore_required_translate_pairs])
    header = header.replace(
        "options",
        f"agent.translate options:\n(aside from {aside_args})",
    )
    agent_translate_opts = "\n".join([header] + rest)

    class CustomFormatter(RawDescriptionHelpFormatter, ArgumentDefaultsHelpFormatter):
        pass

    parser_trans = subparsers.add_parser(
        "translation",
        parents=[base_parser],
        usage=(
            "%(prog)s source_project_dirs [source_project_dirs ...] "
            "[options] [most agent.translate options]"
        ),
        epilog=agent_translate_opts,
        help="run translation (creates a new modified project)",
        formatter_class=CustomFormatter,
    )
    parser_trans.add_argument(
        "--postfix",
        default="",
        help="postfix for directory names (include separator, e.g. _v1)",
    )
    parser_trans.add_argument(
        "--agent_host",
        choices=["local_openai", "remote_openai"],
        required=True,
        help="agent host type",
    )
    parser_trans.add_argument(
        "--default_vllm_args",
        nargs="*",
        default=[
            "--enable-auto-tool-choice",
            "--enable-chunked-prefill",
            "--enable-prefix-caching",
            "--async-scheduling",
        ],
        help="default arguments passed to vLLM in addition to --vllm_args",
    )
    parser_trans.add_argument(
        "--vllm_args",
        dest="vllm_args",
        nargs=REMAINDER,
        default=[],
        help="all arguments after --vllm_args are passed to vLLM",
    )

    # unsafety
    subparsers.add_parser(
        "unsafety",
        parents=[base_parser],
        help="measure unsafety",
    )

    # idiomaticity
    subparsers.add_parser(
        "idiomaticity",
        parents=[base_parser],
        help="measure idiomaticity",
    )

    # tests
    subparsers.add_parser(
        "tests",
        parents=[base_parser],
        help="run tests",
    )

    # clippy
    parser_clippy = subparsers.add_parser(
        "clippy_fix",
        parents=[base_parser],
        help="run clippy fix (creates a new modified project)",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser_clippy.add_argument(
        "--postfix",
        default="",
        help="postfix for directory names (include separator, e.g. _v1)",
    )

    return parser


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    args, partial_translate_args = get_parser().parse_known_args()

    if args.mode == "translation":
        translate_args = Translation.prepare_translate_args(partial_translate_args)
        Translation.run(args, translate_args)

    elif args.mode == "unsafety":
        Unsafety.run(args.source_project_dirs)

    elif args.mode == "idiomaticity":
        Idiomaticity.run(args.source_project_dirs)

    elif args.mode == "tests":
        Tests.run(args.source_project_dirs)

    elif args.mode == "clippy_fix":
        ClippyFix.run(args.source_project_dirs, args.postfix)

    else:
        logger.error(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
