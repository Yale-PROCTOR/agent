import json
import os
import shutil
import subprocess
import time
from argparse import (
    REMAINDER,
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    Namespace,
    RawDescriptionHelpFormatter,
)
from pathlib import Path
from sys import stderr

from pydantic import ValidationError

from idm_agent.config import EngineConfig
from idm_agent.engine import get_local_engine
from idm_agent.runner import LOG_NAME
from idm_agent.testinfra import Testinfra
from idm_agent.translate import get_parser as translate_get_parser
from idm_agent.utils import empty_directory, getLogger, redirect_streams

logger = getLogger(__name__, is_main=True)

TESTS_TIMEOUT_SEC = 3600.0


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

    def run_single(
        project_dir: Path,
        translate_args: list[str],
        apptainer_cmd: list[str],
        res_dir: Path | None = None,
        workdir: Path | None = None,
    ):
        if res_dir is None:
            res_dir = project_dir / "artifacts"
        res_dir.mkdir(parents=True, exist_ok=True)

        args = list(translate_args)
        args.extend(("--project_dir", project_dir.as_posix()))
        args.extend(("--res_dir", res_dir.as_posix()))
        if workdir is not None:
            args.extend(("--workdir", workdir.as_posix()))

        cmd = apptainer_cmd + [
            "uv",
            "run",
            "idm-translate",
            *args,
        ]

        try:
            subprocess.run(
                cmd,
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
            try:
                engine_config = EngineConfig.from_namespace(args)
            except ValidationError as e:
                logger.critical(f"Invalid engine configuration: {e}")
                return

            engine = get_local_engine(engine_config)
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

        translate_args.extend(oracle_args(args))

        try:
            for source_project_dir in args.source_project_dirs:
                source_project_dir = Path(source_project_dir).resolve()
                dest_root = get_project_dir(
                    source_project_dir,
                    args.postfix,
                    args.model_id,
                ).resolve()

                work_dir = dest_root / "work"
                work_project = work_dir / "rust"
                out_dir = dest_root / "out"
                out_project = out_dir / "rust"
                artifacts_dir = dest_root / "artifacts"
                results_dir = artifacts_dir / "results"

                work_dir.mkdir(parents=True, exist_ok=True)
                artifacts_dir.mkdir(parents=True, exist_ok=True)
                results_dir.mkdir(parents=True, exist_ok=True)

                original_cwd = Path.cwd()
                with redirect_streams(artifacts_dir / LOG_NAME):
                    try:
                        copy_rust_project(source_project_dir, work_project)
                        logger.info(
                            f"Processing {source_project_dir} -> {work_project}"
                        )

                        Translation.run_single(
                            work_project,
                            translate_args,
                            apptainer_cmd,
                            res_dir=artifacts_dir,
                            workdir=work_dir,
                        )

                        Unsafety.run_single(
                            work_project, apptainer_cmd, results_dir=results_dir
                        )
                        Idiomaticity.run_single(
                            work_project, apptainer_cmd, results_dir=results_dir
                        )
                        Tests.run_single(
                            work_project,
                            apptainer_cmd,
                            args.test_vectors,
                            args.testinfra_root,
                            results_dir=results_dir,
                        )

                        copy_rust_project(work_project, out_project)
                        shutil.rmtree(out_project / ".git", ignore_errors=True)

                    except Exception as e:
                        logger.error(f"Exception processing {dest_root}", exc_info=e)

                    finally:
                        os.chdir(original_cwd)
                        empty_directory(work_dir)

        finally:
            if engine:
                engine.stop()


class Unsafety:
    def run_single(
        project_dir: Path,
        apptainer_cmd: list[str],
        results_dir: Path | None = None,
    ):
        target_dir = results_dir or (project_dir / "results")
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / "unsafety.json"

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
    def run_single(
        project_dir: Path,
        apptainer_cmd: list[str],
        results_dir: Path | None = None,
    ):
        apptainer_cmd = apptainer_cmd or []
        target_dir = results_dir or (project_dir / "results")
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / "idiomaticity.json"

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
    def run_single(
        project_dir: Path,
        apptainer_cmd: list[str] | None = None,
        test_vectors: Path | None = None,
        testinfra_root: Path | None = None,
        results_dir: Path | None = None,
    ):
        target_dir = results_dir or (project_dir / "results")
        target_dir.mkdir(parents=True, exist_ok=True)
        tests_json = target_dir / "tests.json"

        oracle = Testinfra(
            TESTS_TIMEOUT_SEC,
            test_vectors=test_vectors,
            root=testinfra_root,
            command_prefix=apptainer_cmd or [],
        )

        try:
            evaluation, error = oracle.evaluate(cwd=project_dir)
            if evaluation is None:
                logger.error(f"Tests of {project_dir} did not run: {error}")
                return

            tests_json.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

        except Exception as e:
            logger.error(f"Exception processing {project_dir}", exc_info=e)

    def run(
        project_dirs: list[Path],
        apptainer_cmd: list[str] | None = None,
        test_vectors: Path | None = None,
        testinfra_root: Path | None = None,
    ):
        for project_dir in project_dirs:
            Tests.run_single(project_dir, apptainer_cmd, test_vectors, testinfra_root)


def oracle_args(args: Namespace) -> list[str]:
    """The oracle options of `args` as options of `idm-translate`."""
    forwarded: list[str] = []
    if args.test_vectors is not None:
        forwarded.extend(("--test_vectors", str(args.test_vectors)))
    if args.testinfra_root is not None:
        forwarded.extend(("--testinfra_root", str(args.testinfra_root)))
    return forwarded


def add_oracle_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--test_vectors",
        type=Path,
        default=None,
        help="external test vectors for testinfra, instead of the project's own",
    )
    parser.add_argument(
        "--testinfra_root",
        type=Path,
        default=None,
        help="the test_infrastructure checkout; $PROCTOR_TESTINFRA_ROOT by default",
    )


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
    base_parser.add_argument(
        "--in_apptainer",
        action="store_true",
        help="run in apptainer",
    )
    base_parser.add_argument(
        "--apptainer_common_dir",
        type=Path,
        help="[apptainer|required] common bechmark directory to bind in apptainer",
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
        f"idm_agent.translate options:\n(aside from {aside_args})",
    )
    agent_translate_opts = "\n".join([header] + rest)

    class CustomFormatter(RawDescriptionHelpFormatter, ArgumentDefaultsHelpFormatter):
        pass

    parser_trans = subparsers.add_parser(
        "translation",
        parents=[base_parser],
        usage=(
            "%(prog)s source_project_dirs [source_project_dirs ...] "
            "[options] [most idm_agent.translate options]"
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
        "--engine",
        choices=["vllm", "sglang"],
        default=EngineConfig.default("engine"),
        help="select the local inference engine",
    )
    parser_trans.add_argument(
        "--default_vllm_args",
        nargs="*",
        default=EngineConfig.default("default_vllm_args"),
        help="default arguments passed to vLLM in addition to --engine_args",
    )
    parser_trans.add_argument(
        "--default_sglang_args",
        nargs="*",
        default=EngineConfig.default("default_sglang_args"),
        help="default arguments passed to SGLang in addition to --engine_args",
    )
    parser_trans.add_argument(
        "--engine_args",
        dest="engine_args",
        nargs=REMAINDER,
        default=EngineConfig.default("engine_args"),
        help="all arguments after --engine_args are passed to the "
        "local inference engine specified in --engine",
    )

    add_oracle_arguments(parser_trans)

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
    parser_tests = subparsers.add_parser(
        "tests",
        parents=[base_parser],
        help="run tests with testinfra",
    )
    add_oracle_arguments(parser_tests)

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
            Tests.run(
                args.source_project_dirs,
                apptainer_cmd,
                args.test_vectors,
                args.testinfra_root,
            )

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
