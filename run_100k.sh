MODEL_JOB=$(jobs/submit model-amd ../rascal-runs/fleet100k --exclusive --time=10:00:00 --parsable)

jobs/submit campaign ../rascal-runs/run100k ../rascal-runs/fleet100k \
    --exclusive --mem=200G --time=09:00:00 -d after:$MODEL_JOB -- \
    --agents 100000 --processes 20 --workers 7 --model openai \
    --managers 6 --manager-gib 2 --timeout 28800 --model-wait 3600 \
    --tokenizer "$PWD/../models/Qwen3-8B" \
    --stop-file "$PWD/../rascal-runs/fleet100k/stop"
