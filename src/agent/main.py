import os
import shutil
import socket
import subprocess
import sys
import time
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    Namespace,
    RawDescriptionHelpFormatter,
)
from pathlib import Path

from agent.translate import get_parser as translate_get_parser
from agent.translate import main as translate_main
from agent.utils import getLogger

logger = getLogger(__name__)


def available_port():
    first_port = 8000
    last_port = 8100

    for port in range(first_port, last_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("localhost", port)) != 0:
                return port

    logger.critical("No available port found")
    exit(1)


def start_vllm(log_path, port, model_id, tool_call_parser):
    host = "localhost"
    gpu_mem_util = "0.9"
    max_model_len = "262144"

    logger.info(f"starting vllm on port {port}, logging to {log_path}")

    cmd = [
        "vllm",
        "serve",
        "--host",
        host,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        gpu_mem_util,
        "--max-model-len",
        max_model_len,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        tool_call_parser,
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        model_id,
    ]

    log_file = log_path.open("w")

    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    # wait for vllm to connect
    while True:
        if process.poll() is not None:
            logger.critical("vllm terminated abruptly")
            log_file.close()
            sys.exit(1)

        try:
            with socket.create_connection((host, port), timeout=1):
                break

        except TimeoutError, ConnectionRefusedError, OSError:
            logger.info(f"waiting for vllm to connect to {host}:{port}")
            time.sleep(10)

    logger.info("vllm is connected")
    return process, log_file


def stop_vllm(process, log_file):
    logger.info("shutting down vllm")

    if process:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()

    if log_file:
        log_file.close()

    logger.info("vllm has shut down")


def copy_rust_project(source_dir, dest_dir):
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)

    if dest_path.exists():
        shutil.rmtree(dest_path)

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


_ignore_required_translate_pairs = [
    ("--project_dir", "none"),
    ("--agent_type", "openai"),
]


def _fill_required_translate_args(args: list[str]) -> list[str]:
    new_args = list(args)
    for pair in _ignore_required_translate_pairs:
        if pair[0] not in args:
            new_args.extend(pair)

    return new_args


def _translate_project(translate_args: Namespace):
    res_dir = translate_args.project_dir / "llm"
    res_dir.mkdir(parents=True, exist_ok=True)
    translate_args.res_dir = str(res_dir)

    out_log = res_dir / "log.out"
    err_log = res_dir / "log.err"

    with out_log.open("w") as f_out, err_log.open("w") as f_err:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = f_out
        sys.stderr = f_err

        exc_found = None

        try:
            translate_main(translate_args)
        except Exception as e:
            exc_found = e

        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

            if exc_found:
                sys.stderr.write(f"Error running translation: {exc_found}\n")


def run_translation(args: Namespace, translate_args: Namespace):
    model_id = translate_args.model_id

    vllm_proc = None
    vllm_log_file = None

    if args.agent_host == "local_openai":
        if not args.tool_call_parser:
            logger.critical("--tool_call_parser is required for local_openai")
            exit(1)

        port = available_port()

        vllm_log_dir = Path("vllm_logs")
        vllm_log_dir.mkdir(exist_ok=True)
        vllm_log_path = vllm_log_dir / f"vllm_{int(time.time())}.log"

        vllm_proc, vllm_log_file = start_vllm(
            vllm_log_path, port, model_id, args.tool_call_parser
        )

        translate_args.agent_type = "openai"
        translate_args.base_url = f"http://localhost:{port}/v1"
        translate_args.api_key = "None"

    elif args.agent_host == "remote_openai":
        translate_args.agent_type = "openai"

    else:
        logger.critical(f"Unknown agent_host: {args.agent_host}")
        exit(1)

    for source_project_dir in args.source_project_dirs:
        source_project_dir = Path(source_project_dir).resolve()
        project_dir = get_project_dir(
            source_project_dir, args.postfix, model_id
        ).resolve()

        try:
            copy_rust_project(source_project_dir, project_dir)
            translate_args.project_dir = project_dir
            logger.info(f"Processing {source_project_dir} -> {project_dir}")

            _translate_project(translate_args)

            run_unsafety(args)
            run_idiomaticity(args)
            run_tests(args)

        except Exception as e:
            logger.error(f"Exception processing {project_dir}: {e}")

    if vllm_proc:
        stop_vllm(vllm_proc, vllm_log_file)


def run_unsafety(args):
    for project_dir in args.source_project_dirs:
        out_file = project_dir / "results/unsafety.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with out_file.open("w") as fp:
            subprocess.run(
                ["measure_unsafety", str(project_dir)],
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=True,
            )


def run_idiomaticity(args):
    for project_dir in args.source_project_dirs:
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


def run_tests(args):
    for project_dir in args.source_project_dirs:
        tests_xml = project_dir / "results/tests.xml"
        tests_xml.parent.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            ["run_tests", str(project_dir), str(tests_xml), "--verbose"],
            check=True,
        )


def run_clippy_fix(args):
    for source_project_dir in args.source_project_dirs:
        source_project_dir = Path(source_project_dir)
        project_dir = get_project_dir(
            source_project_dir=source_project_dir,
            postfix=args.postfix,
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
    aside_args = ", ".join([p[0] for p in _ignore_required_translate_pairs])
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
        "--tool_call_parser",
        help="[local_openai|required] the tool_call_parser for vLLM",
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
        translate_arg_list = _fill_required_translate_args(partial_translate_args)
        translate_args = translate_get_parser().parse_args(translate_arg_list)
        run_translation(args, translate_args)

    elif args.mode == "unsafety":
        run_unsafety(args)

    elif args.mode == "idiomaticity":
        run_idiomaticity(args)

    elif args.mode == "tests":
        run_tests(args)

    elif args.mode == "clippy_fix":
        run_clippy_fix(args)

    else:
        logger.error(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
