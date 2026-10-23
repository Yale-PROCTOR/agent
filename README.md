# Rust Idiomaticity Agent

An agentic AI tool that improves the idiomaticity of Rust code by resolving issues originating from rustc and clippy.

## Initial setup
```bash
# initializes uv project and installs necessary git hooks
./setup.sh
```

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

The `evaluation.slurm` configures and invokes the `src/agent/main.py` using the `translation` command. For the usage information, use:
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
