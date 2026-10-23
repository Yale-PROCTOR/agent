# Rust Idiomaticity Agent

An agentic AI tool that improves the idiomaticity of Rust code by resolving issues originating from rustc and clippy.

## Initial setup
```bash
# initializes the uv project and fetches the clippy component
./setup.sh

# development checkouts: also install the git hooks
./setup.sh --hooks
```

## Proctor stage

The agent is also a stage of the [proctor](https://github.com/Yale-PROCTOR/proctor)
pipeline. `stage.toml` declares it as `idiomaticity` and proctor runs it as

```bash
uv run --project <stage-dir> idm-stage --input stage_input.json --output stage_output.json
```

It takes the translated Rust project, copies it to the output destination, resolves its
rustc and clippy lints there and checks that the result builds. The input is never
modified. It is meant to run last, after the test generation stage: with a test package
the project's tests (run by `testinfra`) are checked after every fix and reported at the end.

| Contract | Behavior |
| :--- | :--- |
| `inputs.rust_project` (required) | copied to `outputs.rust_project`; `target/` is not copied |
| `inputs.test_package` (optional) | enables the `testinfra` check, `testinfra run --vectors <test_package>` |
| `outputs.artifacts_dir` | `idiomaticity.log`, the LLM response and status logs, the engine logs and a copy of `stage_output.json` |
| `framework.workdir` | scratch space for the git worktrees |
| `config` | the keys of `[config]` in `stage.toml`, unknown keys are rejected |

The model is always taken from the stage config (`model`), never from `framework.llm`.
The API key is read from the variable named by `api_key_env` (`OPENAI_API_KEY` by default).
With `agent_host = "local_openai"` the stage starts, and stops, a vLLM or SGLang server itself,
which has to be installed in the environment.

```toml
[stages.idiomaticity]
uses = "stages/idiomaticity-agent"
timeout_s = 7200
[stages.idiomaticity.config]
model = "provider/model"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
```

The stage fails when the output does not build, when the input is unusable or when the
agent cannot run; fixes that did not succeed are reported in the metrics, not as a failure.
The metrics are flat: `changed`, `early_exit`, `build_ok`, `initial_lints`, `final_lints`,
`lints_*` and `tasks_*` counters and, with a test package, `tests_total`, `tests_failures`,
`tests_errors` and `tests_ok`. `usage` is absent when no LLM call was made, and
`cost_usd` is null unless the endpoint reported a cost.

Run it by hand on a stage envelope with `uv run idm-stage --input in.json --output out.json`.
`./setup.sh` is the warmup proctor runs; `PROCTOR_TESTINFRA_ROOT` points at the
`test_infrastructure` checkout, by default `src/resources/test_infrastructure`.

## Optionally setup Apptainer

The [apptainer definition](https://github.com/Yale-PROCTOR/proctor/blob/automation/automation/apptainer/apptainer.def)
bundles together all the different tools that need to be present for the tool to work.
```bash
cd apptainer
./setup_apptainer.sh
```

Alternatively, there is a [Dockerfile](https://github.com/Yale-PROCTOR/proctor/blob/automation/automation/Dockerfile)
that follows the apptainer definition.
> The Dockerfile is not integrated in an automated way. You have to build the image and
  then download/copy this repository inside the docker container.

## Run evaluation


```bash
cd evaluation

# modify/copy the `evaluation.slurm` accordingly

# run locally
./evaluation.slurm &>log.err &

# or submit as a slurm job
sbatch evaluation.slurm
```

The `evaluation.slurm` configures and invokes the `src/idm_agent/main.py` using the `translation` command. For the usage information, use:
```
# translation specific usage
uv run idm-main translation --help
```

## Project scripts

Some useful scripts that the `pyproject.toml` exposes in order to run as main files are:

- idm-main
- idm-translate
- idm-stage (the proctor pipeline stage)
- clippy
- compile

For specific usage information, use:
```
uv run <name> --help
```
