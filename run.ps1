param(
    [Parameter(Position = 0)]
    [ValidateSet("pipeline", "data", "report", "app", "test", "lint")]
    [string]$Command = "pipeline"
)

$env:PYTHONPATH = "src"

switch ($Command) {
    "pipeline" { python -m silkroad_lens.pipeline --config configs/base.yaml }
    "data"     { python -m silkroad_lens.data.load --config configs/base.yaml }
    "report"   { python -m silkroad_lens.reporting --config configs/base.yaml }
    "app"      { python -m streamlit run src/silkroad_lens/app.py }
    "test"     { python -m pytest -q }
    "lint"     { python -m ruff check src tests }
}
