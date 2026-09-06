from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import typer

app = typer.Typer(name="claimroute", help="Type-routed hallucination detection for RAG faithfulness.")


@app.command()
def verify(
    context: str = typer.Option(..., help="Source context"),
    question: str = typer.Option(..., help="Query/question"),
    answer: str = typer.Option(..., help="Generated answer to verify"),
    output: str = typer.Option("json", help="Output format: json or text"),
):
    from claimroute.pipeline import ClaimRoutePipeline
    from rt4chart.dto import Sample

    pipeline = ClaimRoutePipeline()
    sample = Sample(
        sample_id="cli-single",
        task_type="QA",
        context=context,
        question=question,
        answer=answer,
    )
    result = asyncio.run(pipeline.averify(sample))

    if output == "json":
        typer.echo(result.model_dump_json(indent=2))
    else:
        typer.echo(f"Hallucinated: {result.hallucinated}")
        typer.echo(f"Claims: {result.summary.n_claims}")
        typer.echo(f"  Entailed: {result.summary.n_entailed}")
        typer.echo(f"  Contradicted: {result.summary.n_contradicted}")
        typer.echo(f"  Not in context: {result.summary.n_not_in_context}")
        for cj in result.claims:
            icon = {"entailed": "+", "contradicted": "X", "not_in_context": "?"}[cj.status.value]
            typer.echo(f"  [{icon}] {cj.claim.text}")


@app.command()
def batch(
    input_file: Path = typer.Argument(..., help="JSONL file with samples"),
    output_file: Path = typer.Option(None, help="Output JSONL file"),
    concurrency: int = typer.Option(4, help="Max concurrent verifications"),
):
    from claimroute.pipeline import ClaimRoutePipeline
    from rt4chart.dto import Sample

    pipeline = ClaimRoutePipeline()
    samples = []
    with open(input_file, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            samples.append(
                Sample(
                    sample_id=data.get("sample_id", f"batch-{len(samples)}"),
                    task_type=data.get("task_type", "QA"),
                    context=data["context"],
                    question=data["question"],
                    answer=data["answer"],
                )
            )

    results = asyncio.run(pipeline.averify_batch(samples, concurrency=concurrency))

    out = output_file.open("w", encoding="utf-8") if output_file else sys.stdout
    for r in results:
        out.write(r.model_dump_json() + "\n")
    if output_file:
        out.close()
        typer.echo(f"Wrote {len(results)} results to {output_file}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
):
    import uvicorn

    uvicorn.run("claimroute.api.app:app", host=host, port=port, reload=reload)


@app.command()
def evaluate(
    response_jsonl: Path = typer.Option(..., help="Path to response.jsonl"),
    source_info_jsonl: Path = typer.Option(..., help="Path to source_info.jsonl"),
    output_dir: Path = typer.Option(Path("results"), help="Output directory"),
    split: str = typer.Option("test", help="Dataset split: train, test, or all"),
    limit: int = typer.Option(None, help="Max samples to evaluate"),
    concurrency: int = typer.Option(4, help="Max concurrent verifications"),
    calibration_dir: Path = typer.Option(None, help="Load calibration from this dir"),
):
    from claimroute.eval.runner import run_gate1_evaluation

    report = run_gate1_evaluation(
        response_jsonl=response_jsonl,
        source_info_jsonl=source_info_jsonl,
        output_dir=output_dir,
        split=split,
        limit=limit,
        concurrency=concurrency,
        calibration_dir=calibration_dir,
    )
    summary = report.summary()
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"\nResults saved to {output_dir}/")


@app.command()
def calibrate(
    data_file: Path = typer.Argument(..., help="JSONL with (claim_type, score, label) tuples"),
    output_dir: Path = typer.Option(Path("calibration"), help="Save calibration models here"),
):
    from claimroute.calibrate.platt import PlattCalibrator
    from claimroute.types import ClaimType

    records = []
    with open(data_file, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            records.append((ClaimType.from_str(d["claim_type"]), d["score"], d["label"]))

    cal = PlattCalibrator.train(records)
    cal.save(output_dir)
    typer.echo(f"Saved calibration models to {output_dir}")


if __name__ == "__main__":
    app()
