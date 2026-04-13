import json
import subprocess
from pathlib import Path

from src.attacks import apply_named_attack
from src.evaluation_suite import write_jsonl


def _run(command, cwd, env=None):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def run_semamark_generation(
    *,
    semamark_dir,
    output_dir,
    model_name_or_path,
    cl_mlp_model_path,
    hf_cache_dir,
    num_samples,
    max_new_tokens,
    min_prompt_tokens,
    gamma=0.25,
    delta=2.0,
    cl_k=15,
    cl_discrete_value_number=5,
    mean_pooling=True,
    cl_pooling_method="weighted_former_k",
    flag_kmeans=False,
    use_gpu=True,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "python3",
        "generation_pipeline.py",
        f"--model_name_or_path={model_name_or_path}",
        "--dataset_name=wikitext",
        "--dataset_config_name=wikitext-103-raw-v1",
        "--dataset_split=test",
        f"--max_new_tokens={max_new_tokens}",
        f"--min_prompt_tokens={min_prompt_tokens}",
        f"--min_generations={num_samples}",
        "--input_truncation_strategy=completion_length",
        "--input_filtering_strategy=prompt_and_completion_length",
        "--output_filtering_strategy=max_new_tokens",
        "--seeding_scheme=sem",
        f"--gamma={gamma}",
        f"--delta={delta}",
        "--wandb=False",
        "--verbose=True",
        "--generation_batch_size=1",
        "--stream_dataset=False",
        "--load_fp16=False",
        f"--use_gpu={str(use_gpu)}",
        "--num_beams=1",
        "--use_sampling=True",
        f"--cl_mlp_model_path={cl_mlp_model_path}",
        f"--mean_pooling={str(mean_pooling)}",
        f"--cl_pooling_method={cl_pooling_method}",
        f"--cl_discrete_value_number={cl_discrete_value_number}",
        f"--cl_k={cl_k}",
        f"--flag_kmeans={str(flag_kmeans)}",
        f"--output_dir={output_dir}",
        "--overwrite=True",
        f"--hf_cache_dir={hf_cache_dir}",
        f"--limit_indices={max(10, num_samples * 10)}",
    ]
    env = {
        **__import__("os").environ,
        "HF_HOME": str(hf_cache_dir),
        "TRANSFORMERS_CACHE": str(hf_cache_dir),
    }
    _run(command, cwd=semamark_dir, env=env)
    return output_dir


def load_semamark_records(input_dir):
    input_dir = Path(input_dir)
    path = input_dir / "gen_table.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_semamark_attacked_dir(
    *,
    input_dir,
    output_dir,
    attack_method,
    vocab,
    synonym_clusters,
    substitution_rate,
    deletion_rate,
    insertion_rate,
    edit_fraction,
    copy_paste_segment_tokens,
    copy_paste_num_insertions,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_semamark_records(input_dir)
    attacked = []
    for idx, record in enumerate(records):
        attacked_text = apply_named_attack(
            attack_method,
            record["w_wm_output"],
            seed=idx,
            vocab=vocab,
            donor_text=record.get("no_wm_output", record.get("baseline_completion", record["w_wm_output"])),
            synonym_clusters=synonym_clusters,
            substitution_rate=substitution_rate,
            deletion_rate=deletion_rate,
            insertion_rate=insertion_rate,
            edit_fraction=edit_fraction,
            copy_paste_segment_tokens=copy_paste_segment_tokens,
            copy_paste_num_insertions=copy_paste_num_insertions,
        )
        attacked.append(
            {
                **record,
                "w_wm_output_attacked": attacked_text,
            }
        )

    write_jsonl(attacked, output_dir / "gen_table_attacked.jsonl")
    write_jsonl(records, output_dir / "gen_table.jsonl")
    meta_path = input_dir / "gen_table_meta.json"
    if meta_path.exists():
        (output_dir / "gen_table_meta.json").write_text(meta_path.read_text(encoding="utf-8"), encoding="utf-8")
    return output_dir


def run_semamark_evaluation(
    *,
    semamark_dir,
    input_dir,
    output_dir,
    model_name_or_path,
    cl_mlp_model_path,
    hf_cache_dir,
    gamma=0.25,
    delta=2.0,
    cl_k=15,
    cl_discrete_value_number=5,
    mean_pooling=True,
    cl_pooling_method="weighted_former_k",
    flag_kmeans=False,
    z_threshold=4.0,
    use_gpu=True,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "python3",
        "simple_evaluation.py",
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--model_name_or_path={model_name_or_path}",
        f"--cl_mlp_model_path={cl_mlp_model_path}",
        "--seeding_scheme=sem",
        f"--gamma={gamma}",
        f"--delta={delta}",
        f"--mean_pooling={str(mean_pooling)}",
        f"--cl_pooling_method={cl_pooling_method}",
        f"--cl_discrete_value_number={cl_discrete_value_number}",
        f"--cl_k={cl_k}",
        f"--flag_kmeans={str(flag_kmeans)}",
        f"--z_threshold={z_threshold}",
        f"--use_gpu={str(use_gpu)}",
        f"--hf_cache_dir={hf_cache_dir}",
    ]
    env = {
        **__import__("os").environ,
        "HF_HOME": str(hf_cache_dir),
        "TRANSFORMERS_CACHE": str(hf_cache_dir),
    }
    _run(command, cwd=semamark_dir, env=env)
    result_path = output_dir / "detection_results.json"
    return json.loads(result_path.read_text(encoding="utf-8"))


def summarize_semamark_results(clean_results, attacked_results, target_fpr):
    baseline_scores = [result["z_score"] for result in clean_results.get("baseline_results", [])]
    threshold = 0.0
    if baseline_scores:
        threshold = max(baseline_scores) + 1.0
        for candidate in sorted(set(baseline_scores)):
            if sum(score >= candidate for score in baseline_scores) / len(baseline_scores) <= target_fpr:
                threshold = candidate
                break

    clean_scores = [result["z_score"] for result in clean_results.get("watermarked_results", [])]
    attacked_scores = [result["z_score"] for result in attacked_results.get("watermarked_results", [])]
    return {
        "threshold": threshold,
        "target_fpr": target_fpr,
        "observed_fpr": (
            sum(score >= threshold for score in baseline_scores) / len(baseline_scores)
            if baseline_scores
            else 0.0
        ),
        "clean_tpr": (
            sum(score >= threshold for score in clean_scores) / len(clean_scores)
            if clean_scores
            else 0.0
        ),
        "attacked_tpr": (
            sum(score >= threshold for score in attacked_scores) / len(attacked_scores)
            if attacked_scores
            else 0.0
        ),
        "avg_clean_z": sum(clean_scores) / len(clean_scores) if clean_scores else 0.0,
        "avg_attacked_z": sum(attacked_scores) / len(attacked_scores) if attacked_scores else 0.0,
        "avg_baseline_z": sum(baseline_scores) / len(baseline_scores) if baseline_scores else 0.0,
        "clean_result_count": len(clean_scores),
        "attacked_result_count": len(attacked_scores),
    }
