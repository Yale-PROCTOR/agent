import os
import shutil
import socket
import subprocess
import time
from abc import abstractmethod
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
from agent.utils import getLogger

logger = getLogger(__name__, is_main=True)


class Apptainer:
    TMP_DIR = Path("/tmp")
    VAR_TMP_DIR = Path("/var/tmp")
    HF_HOME = Path(os.getenv("HF_HOME", "/tmp")).resolve()
    VLLM_CACHE_ROOT = Path(os.getenv("VLLM_CACHE_ROOT", "/tmp")).resolve()
    VLLM_CONFIG_ROOT = Path(os.getenv("VLLM_CONFIG_ROOT", "/tmp")).resolve()

    ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
    APPTAINER_DIR = ROOT_DIR / "apptainer"
    APPTAINER_SIF = APPTAINER_DIR / "apptainer.sif"
    APPTAINER_OVERLAY = APPTAINER_DIR / os.getenv("APP_IMG", "apptainer_ext3.img")

    _BINDS: list[Path] = [
        TMP_DIR,
        VAR_TMP_DIR,
        HF_HOME,
        VLLM_CACHE_ROOT,
        VLLM_CONFIG_ROOT,
        ROOT_DIR,
    ]

    _ENVS: list[str] = [
        f"HF_HOME={HF_HOME}",
        f"VLLM_CACHE_ROOT={VLLM_CACHE_ROOT}",
        f"VLLM_CONFIG_ROOT={VLLM_CONFIG_ROOT}",
    ]

    def __init__(self):
        self.instance_name = f"agent_{time.time_ns()}"

    def start(self, common_bench_dir: Path):
        bind_args = []
        for bind_path in [common_bench_dir] + Apptainer._BINDS:
            bind_args.extend(["--bind", bind_path.as_posix()])

        env_args = []
        for env_str in Apptainer._ENVS:
            env_args.extend(["--env", env_str])

        cmd = [
            "env",
            "-u",
            "DBUS_SESSION_BUS_ADDRESS",
            "-u",
            "XDG_RUNTIME_DIR",
            "apptainer",
            "instance",
            "start",
            "--nv",
            "--overlay",
            Apptainer.APPTAINER_OVERLAY.as_posix(),
            "--containall",
            *bind_args,
            *env_args,
            Apptainer.APPTAINER_SIF.as_posix(),
            self.instance_name,
        ]
        logger.info(f"Starting apptainer instance: {self.instance_name}")
        subprocess.run(cmd, check=True)

    def stop(self):
        cmd = [
            "apptainer",
            "instance",
            "stop",
            self.instance_name,
        ]
        logger.info(f"Stopping apptainer instance: {self.instance_name}")
        subprocess.run(cmd, check=True)

    def create_command(self) -> list[str]:
        return [
            "apptainer",
            "exec",
            "--pwd",
            Apptainer.ROOT_DIR.as_posix(),
            f"instance://{self.instance_name}",
        ]


class InferenceEngine:
    def __init__(
        self,
        name: str,
        first_port: int,
        last_port: int,
    ):
        self.name = name
        self.first_port = first_port
        self.last_port = last_port
        self.base_url: str | None = None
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

    @abstractmethod
    def _create_cmd_info(
        self,
        model_id: str,
        host: str,
        port: int,
        args: list[str],
    ) -> tuple[str, list[str]]:
        raise NotImplementedError()

    def start(
        self,
        model_id: str,
        args: list[str],
        port: int | None = None,
    ) -> bool:
        host = "localhost"
        name = self.name

        log_dir = Path(f"{name}_logs")
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"{name}_{time.time_ns()}.log"
        log_fp = log_path.open("w")

        if port is None:
            port = self.get_available_port(self.first_port, self.last_port)
            if port is None:
                range = f"[{self.first_port}, {self.last_port}]"
                logger.critical(f"No available port found in {range}")
                return False

        base_url, cmd = self._create_cmd_info(model_id, host, port, args)

        logger.info(
            f"starting local inference engine\n"
            f"name: {name}\n"
            f"port: {port}\n"
            f"logs: {log_path}\n"
            f"cmd: {' '.join(cmd)}\n"
        )

        process = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # wait for the executable to connect
        while True:
            if process.poll() is not None:
                logger.critical(f"{name} terminated abruptly")
                log_fp.close()
                return False

            try:
                with socket.create_connection((host, port), timeout=1):
                    break

            except (TimeoutError, ConnectionRefusedError, OSError):
                logger.info(f"waiting for {name} to connect to {host}:{port}")
                time.sleep(10)

        logger.info(f"{name} is connected")

        self.process = process
        self.log_fp = log_fp
        self.base_url = base_url
        return True

    def stop(self):
        logger.info(f"shutting down {self.name}")

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()

        if self.log_fp:
            self.log_fp.close()

        logger.info(f"{self.name} has shut down")


class VLLM(InferenceEngine):
    def __init__(
        self,
        first_port: int = 8000,
        last_port: int = 8100,
    ):
        super().__init__(
            name="vllm",
            first_port=first_port,
            last_port=last_port,
        )

    def _create_cmd_info(
        self,
        model_id: str,
        host: str,
        port: int,
        args: list[str],
    ) -> tuple[str, list[str]]:
        base_url = f"http://localhost:{port}/v1"

        cmd = [
            "vllm",
            "serve",
            "--host",
            host,
            "--port",
            f"{port}",
            *args,
            model_id,
        ]

        return base_url, cmd


class SGLang(InferenceEngine):
    def __init__(
        self,
        first_port: int = 8000,
        last_port: int = 8100,
    ):
        super().__init__(
            name="sglang",
            first_port=first_port,
            last_port=last_port,
        )

    def _create_cmd_info(
        self,
        model_id: str,
        host: str,
        port: int,
        args: list[str],
    ) -> tuple[str, list[str]]:
        base_url = f"http://localhost:{port}/v1"

        cmd = [
            "sglang",
            "--host",
            host,
            "--port",
            f"{port}",
            "--model-path",
            model_id,
            *args,
        ]

        return base_url, cmd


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
        ("--model_id", "none"),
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

    def get_local_engine(model_id: str, args: Namespace) -> InferenceEngine | None:
        if "--tool-call-parser" not in args.engine_args:
            logger.critical(
                "required for local_openai: --engine_args --tool-call-parser <name>"
            )
            return None

        engine_info = {
            "vllm": (VLLM, args.default_vllm_args),
            "sglang": (SGLang, args.default_sglang_args),
        }

        engine_cls, default_engine_args = engine_info.get(args.engine, (None, None))
        if engine_cls is None:
            logger.info(f"Not supported engine: {args.engine}")
            return None

        engine: InferenceEngine = engine_cls()
        all_engine_args = default_engine_args + args.engine_args
        ok = engine.start(model_id, all_engine_args)
        if not ok:
            return None

        return engine

    def run_single(
        project_dir: Path,
        translate_args: list[str],
        apptainer_cmd: list[str],
    ):
        res_dir = project_dir / "llm"
        res_dir.mkdir(parents=True, exist_ok=True)

        out_log = res_dir / "log.out"
        err_log = res_dir / "log.err"

        translate_args.extend(("--project_dir", project_dir.as_posix()))
        translate_args.extend(("--res_dir", res_dir.as_posix()))

        cmd = apptainer_cmd + [
            "uv",
            "run",
            "translate",
            *translate_args,
        ]

        try:
            with (
                out_log.open("w") as out_fp,
                err_log.open("w") as err_fp,
            ):
                subprocess.run(
                    cmd,
                    stdout=out_fp,
                    stderr=err_fp,
                    check=True,
                )

        except Exception as e:
            logger.error(f"Exception during translation of {project_dir}", exc_info=e)

    def run(
        args: Namespace,
        translate_args: list[str],
        apptainer_cmd: list[str],
    ):
        engine = None

        if args.agent_host == "local_openai":
            engine = Translation.get_local_engine(args.model_id, args)
            if not engine:
                logger.critical("Failed to initialize engine")
                return

            translate_args.extend(("--model_id", f"hosted_vllm/{args.model_id}"))
            translate_args.extend(("--agent_type", "openai"))
            translate_args.extend(("--base_url", str(engine.base_url)))
            translate_args.extend(("--api_key", "none"))

        elif args.agent_host == "remote_openai":
            translate_args.extend(("--model_id", args.model_id))
            translate_args.extend(("--agent_type", "openai"))

        else:
            logger.critical(f"Unknown agent_host: {args.agent_host}")
            return

        try:
            for source_project_dir in args.source_project_dirs:
                source_project_dir = Path(source_project_dir).resolve()
                project_dir = get_project_dir(
                    source_project_dir,
                    args.postfix,
                    args.model_id,
                ).resolve()

                try:
                    copy_rust_project(source_project_dir, project_dir)
                    logger.info(f"Processing {source_project_dir} -> {project_dir}")

                    Translation.run_single(
                        project_dir,
                        translate_args,
                        apptainer_cmd,
                    )

                    Unsafety.run_single(project_dir, apptainer_cmd)
                    Idiomaticity.run_single(project_dir, apptainer_cmd)
                    Tests.run_single(project_dir, apptainer_cmd)

                except Exception as e:
                    logger.error(f"Exception processing {project_dir}", exc_info=e)

        finally:
            if engine:
                engine.stop()


class Unsafety:
    def run_single(project_dir: Path, apptainer_cmd: list[str]):
        out_file = project_dir / "results/unsafety.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        cmd = apptainer_cmd + [
            "measure_unsafety",
            str(project_dir),
        ]

        try:
            with out_file.open("w+") as fp:
                subprocess.run(
                    cmd,
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
                print(out_file.read_text(), file=stderr)

        except Exception as e:
            logger.error(f"Exception processing {project_dir}", exc_info=e)

    def run(project_dirs: list[Path], apptainer_cmd: list[str]):
        for project_dir in project_dirs:
            Unsafety.run_single(project_dir, apptainer_cmd)


class Idiomaticity:
    def run_single(project_dir: Path, apptainer_cmd: list[str]):
        apptainer_cmd = apptainer_cmd or []
        out_file = project_dir / "results/idiomaticity.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        cmd = apptainer_cmd + [
            "measure_idiomaticity",
            "--include_ccc",
            "--output",
            str(out_file),
            str(project_dir),
        ]

        try:
            subprocess.run(cmd, check=True)

        except Exception as e:
            logger.error(f"Exception processing {project_dir}", exc_info=e)

    def run(project_dirs: list[Path], apptainer_cmd: list[str]):
        for project_dir in project_dirs:
            Idiomaticity.run_single(project_dir, apptainer_cmd)


class Tests:
    def run_single(project_dir: Path, apptainer_cmd: list[str] | None = None):
        apptainer_cmd = apptainer_cmd or []
        tests_xml = project_dir / "results/tests.xml"
        tests_xml.parent.mkdir(parents=True, exist_ok=True)

        cmd = apptainer_cmd + [
            "run_tests",
            str(project_dir),
            str(tests_xml),
            "--verbose",
        ]

        try:
            subprocess.run(cmd, check=True)

        except Exception as e:
            logger.error(f"Exception processing {project_dir}", exc_info=e)

    def run(project_dirs: list[Path], apptainer_cmd: list[str] | None = None):
        for project_dir in project_dirs:
            Tests.run_single(project_dir, apptainer_cmd)


class ClippyFix:
    def run_single(
        source_project_dir: Path,
        postfix: str,
        apptainer_cmd: list[str],
    ):
        apptainer_cmd = apptainer_cmd or []
        source_project_dir = Path(source_project_dir)
        project_dir = get_project_dir(
            source_project_dir=source_project_dir,
            postfix=postfix,
            infix="_clippy_fix",
        )
        copy_rust_project(source_project_dir, project_dir)

        logger.info(f"Running clippy --fix in {project_dir}")

        cmd = apptainer_cmd + [
            "cargo",
            "clippy",
            "--fix",
            "--allow-no-vcs",
            "--allow-dirty",
            "--manifest-path",
            str(project_dir / "Cargo.toml"),
        ]

        try:
            while True:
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

        except Exception as e:
            logger.error(f"Exception processing {project_dir}", exc_info=e)

    def run(
        source_project_dirs: list[Path],
        postfix: str,
        apptainer_cmd: list[str],
    ):
        for source_project_dir in source_project_dirs:
            ClippyFix.run_single(source_project_dir, postfix, apptainer_cmd)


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
        "--model_id",
        type=str,
        required=True,
        help="the identifier of the model",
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
        "--in_apptainer",
        action="store_true",
        help="run translation in apptainer",
    )
    parser_trans.add_argument(
        "--apptainer_common_dir",
        type=Path,
        help="[apptainer|required] common bechmark directory to bind in apptainer",
    )
    parser_trans.add_argument(
        "--engine",
        choices=["vllm", "sglang"],
        default="vllm",
        help="select the local inference engine",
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
        help="default arguments passed to vLLM in addition to --engine_args",
    )
    parser_trans.add_argument(
        "--default_sglang_args",
        nargs="*",
        default=[
            "--chunked-prefill-size",
            "1024",
            "--enable-p2p-check",
        ],
        help="default arguments passed to SGLang in addition to --engine_args",
    )
    parser_trans.add_argument(
        "--engine_args",
        dest="engine_args",
        nargs=REMAINDER,
        default=[],
        help="all arguments after --engine_args are passed to the "
        "local inference engine specified in --engine",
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

    args, translate_args = get_parser().parse_known_args()

    apptainer = None
    apptainer_cmd = []

    if args.in_apptainer:
        if args.apptainer_common_dir is None:
            logger.critical("--apptainer_common_dir is required for the apptainer")
            return

        apptainer = Apptainer()
        try:
            apptainer.start(args.apptainer_common_dir)
            apptainer_cmd = apptainer.create_command()
        except Exception as e:
            logger.critical(f"Failed to start Apptainer instance: {e}")
            return

    try:
        if args.mode == "translation":
            Translation.run(args, translate_args, apptainer_cmd)

        elif args.mode == "unsafety":
            Unsafety.run(args.source_project_dirs, apptainer_cmd)

        elif args.mode == "idiomaticity":
            Idiomaticity.run(args.source_project_dirs, apptainer_cmd)

        elif args.mode == "tests":
            Tests.run(args.source_project_dirs, apptainer_cmd)

        elif args.mode == "clippy_fix":
            ClippyFix.run(args.source_project_dirs, args.postfix, apptainer_cmd)

        else:
            logger.error(f"Unknown mode: {args.mode}")

    finally:
        if apptainer:
            try:
                apptainer.stop()
            except Exception as e:
                logger.error(f"Failed to stop Apptainer instance: {e}")


if __name__ == "__main__":
    main()
