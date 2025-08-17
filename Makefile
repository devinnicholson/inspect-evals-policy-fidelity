# Convenience targets (HF default)
.PHONY: hf-cpu hf-mps hf-cuda view bundle exp-policy-fidelity test clean

hf-cpu:
	INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
	inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cpu -M do_sample=false

hf-mps:
	INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
	inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=mps -M do_sample=false

hf-cuda:
	INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
	inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cuda:0 -M do_sample=false

view:
	inspect view --log-dir logs

bundle:
	inspect view bundle --log-dir logs --output-dir docs --overwrite

exp-policy-fidelity:
	INSPECT_LOG_DIR=logs/nonstrict STRICT_JSON=0 \
	INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
	inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cpu -M do_sample=false || true
	INSPECT_LOG_DIR=logs/strict STRICT_JSON=1 \
	INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
	inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cpu -M do_sample=false || true
	inspect view bundle --log-dir logs/nonstrict --output-dir docs/policy-fidelity/nonstrict --overwrite || true
	inspect view bundle --log-dir logs/strict --output-dir docs/policy-fidelity/strict --overwrite || true

test:
	pytest -q

clean:
	rm -rf logs docs __pycache__ .pytest_cache
