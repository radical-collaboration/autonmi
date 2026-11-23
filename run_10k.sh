MODEL_JOB=$(jobs/submit model-amd ../rascal-runs/fleet10k-2nodes --exclusive --time=02:00:00 --parsable)

jobs/submit campaign ../rascal-runs/run10k-2nodes ../rascal-runs/fleet10k-2nodes \
    --exclusive --nodes=2 --mem=200G --time=02:00:00 -d after:$MODEL_JOB -- \
    --agents 10000 --processes 4 --workers 35 --model openai \
    --managers 4 --manager-gib 2 --timeout 28800 --model-wait 3600 \
    --tokenizer "$PWD/../models/Qwen3-8B" \
    --stop-file "$PWD/../rascal-runs/fleet10k-2nodes/stop"
