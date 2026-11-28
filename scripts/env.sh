# Source from the project root: source scripts/env.sh
# Works in bash and zsh with the project-local virtual environment.
if [ ! -x "$PWD/.venv/bin/python" ]; then
    echo "Run from the project root after creating .venv and installing requirements.txt." >&2
    return 1
fi

export SUMO_HOME="$("$PWD/.venv/bin/python" -c 'from pathlib import Path; import sumo; print(Path(sumo.__file__).parent)')"
export PATH="$PWD/.venv/bin:$SUMO_HOME/bin:$PATH"
echo "SUMO_HOME = $SUMO_HOME"
sumo --version
