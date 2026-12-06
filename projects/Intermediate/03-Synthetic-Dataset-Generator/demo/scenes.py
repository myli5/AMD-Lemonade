"""Storyboard for the narrated demo video.

Each scene has narration sentences and (optionally) PowerShell commands that
record.py really executes; render.py turns the recording into a video.
A sentence is either a plain string, or (caption, spoken) when the text-to-speech
needs a pronunciation different from the on-screen caption.
"""

PORTS_CMD = (
    "$ids = @((Get-Process LemonadeServer, llama-server -ErrorAction SilentlyContinue).Id)\n"
    "netstat -ano | Select-String LISTENING | Where-Object { $ids -contains [int](($_.Line.Trim() -split '\\s+')[-1]) }"
)

SCENES = [
    {
        "id": "intro", "kind": "card",
        "title": "Synthetic Dataset Generation with Lemonade",
        "subtitle": "Local LLMs  ·  no cloud  ·  no API keys",
        "bullets": ["Start Lemonade Server & check its ports", "Load generator, judge & embedding models",
                    "Generate, judge and de-duplicate a dataset", "Inspect the output", "Shut everything down"],
        "narration": [
            "Welcome! In this demo, we'll generate a synthetic training dataset entirely on a local machine, using Lemonade Server.",
            "We'll go from start to finish: start the server, open and check its ports, load the models, generate and inspect the data, and finally shut everything down cleanly.",
            "Nothing leaves your computer, and there are no API keys or cloud costs.",
        ],
    },
    {
        "id": "project", "title": "The project",
        "commands": ["Get-ChildItem -Recurse -File -Exclude *.pyc -Path generate.py, README.md, synthgen, configs, seeds | Resolve-Path -Relative"],
        "narration": [
            ("Here's the project. generate.py is the command-line entry point.",
             "Here's the project. generate dot pie is the command-line entry point."),
            ("The synthgen package holds a small Lemonade client and the six-stage pipeline.",
             "The synth gen package holds a small Lemonade client and the six-stage pipeline."),
            ("configs holds example settings, and seeds/docs holds the source documents.",
             "The configs folder holds example settings, and seeds, docs holds the source documents."),
        ],
    },
    {
        "id": "check", "title": "Step 1 · Confirm nothing is running",
        "commands": ['curl.exe -s -m 3 http://127.0.0.1:13305/api/v1/health; "curl exit code: $LASTEXITCODE  (7 = connection refused)"'],
        "narration": [
            "First, let's confirm nothing is running yet.",
            ("curl can't connect to Lemonade's default port, 13305, and exits with code 7: connection refused.",
             "Curl can't connect to Lemonade's default port, one three three oh five, and exits with code seven: connection refused."),
        ],
    },
    {
        "id": "start", "title": "Step 2 · Start Lemonade Server",
        "commands": [
            '$env:PATH += ";$env:LOCALAPPDATA\\lemonade_server\\bin"\nStart-Process LemonadeServer.exe -WindowStyle Hidden',
            'while (-not (curl.exe -s -m 2 http://127.0.0.1:13305/api/v1/health)) { Start-Sleep 1 }; "Lemonade Server is up"',
            "lemonade status",
        ],
        "narration": [
            "Now we start the server.",
            "We add Lemonade's bin folder to the PATH, then launch Lemonade Server as a hidden background process.",
            "A small loop polls the health endpoint until it answers.",
            ("lemonade status confirms the server is running, with no models loaded yet.",
             "Lemonade status confirms the server is running, with no models loaded yet."),
        ],
    },
    {
        "id": "ports", "title": "Step 3 · Ports opened by the server",
        "commands": [PORTS_CMD,
                     "Invoke-RestMethod http://127.0.0.1:13305/api/v1/health | Select-Object status, version, websocket_port"],
        "narration": [
            "Starting the server opens two ports.",
            ("Port 13305 is the OpenAI-compatible HTTP API that our pipeline talks to.",
             "Port one three three oh five is the OpenAI-compatible HTTP API that our pipeline talks to."),
            ("Port 9000 is a WebSocket port for live updates.", "Port nine thousand is a WebSocket port for live updates."),
            ("Both are bound to 127.0.0.1, so they're reachable only from this machine. That's what we want for local work.",
             "Both are bound to one two seven, dot zero, dot zero, dot one, so they're reachable only from this machine. That's what we want for local work."),
        ],
    },
    {
        "id": "lan", "title": "Optional · Open the port to your network",
        "commands": [
            "# Only for LAN access, from an Administrator PowerShell:\n"
            "#   lemonade config set host=0.0.0.0\n"
            'New-NetFirewallRule -DisplayName "Lemonade API" -Direction Inbound -Protocol TCP -LocalPort 13305 -Action Allow -Profile Private -WhatIf',
        ],
        "narration": [
            "To let other machines on your network use this server, you'd make two changes from an administrator PowerShell.",
            ("First, set the server host to 0.0.0.0.", "First, set the server host to zero dot zero dot zero dot zero."),
            ("Then add an inbound Windows Firewall rule for port 13305.",
             "Then add an inbound Windows Firewall rule for port one three three oh five."),
            ("We run the firewall command with -WhatIf, so it only previews the change. In this demo the server stays local.",
             "We run the firewall command with the What If switch, so it only previews the change. In this demo the server stays local."),
        ],
    },
    {
        "id": "load", "title": "Step 4 · Load the models",
        "commands": ["lemonade load Qwen3-4B-GGUF", "lemonade load nomic-embed-text-v1-GGUF", PORTS_CMD],
        "narration": [
            ("Next, we load the two models the pipeline uses: Qwen3-4B as the generator and judge, and Nomic Embed Text to remove duplicates.",
             "Next, we load the two models the pipeline uses: Qwen three, four B, as the generator and judge, and Nomic Embed Text to remove duplicates."),
            ("Lemonade runs each model in its own llama-server backend.", "Lemonade runs each model in its own llama server backend."),
            "Listing the ports again shows a new local port for each backend.",
            "Lemonade manages these ports for you, so you never need to open them.",
        ],
    },
    {
        "id": "config", "title": "Step 5 · Choose the source and settings",
        "commands": ["Get-ChildItem seeds\\docs -Name", "Get-Content configs\\documents_example.json -TotalCount 12"],
        "narration": [
            "We'll use documents mode, which builds question-and-answer pairs from our own files.",
            "The sample here is a fictional returns and warranty policy.",
            "The config sets the personas, task types and difficulty levels that give the dataset its variety, plus which models to use.",
        ],
    },
    {
        "id": "generate", "title": "Step 6 · Generate the dataset",
        "commands": ["python generate.py configs\\documents_example.json --samples 2 --fresh"],
        "narration": [
            "Now we run the generator.",
            "It splits the document into passages, writes realistic user questions, and answers each one using only its passage.",
            "Next, the model acts as a strict judge and scores every pair from one to ten, so weak samples are dropped.",
            "Last, embeddings catch near-duplicates.",
            "This part is shown sped up.",
        ],
    },
    {
        "id": "inspect", "title": "Step 7 · Inspect the results",
        "commands": ["Get-ChildItem output\\documents -Name", "python demo\\show_sample.py output\\documents"],
        "narration": [
            "The output folder has the dataset in chat format and Alpaca format, a train and validation split, the raw data with judge scores, and a stats file.",
            "Here's one finished sample: a realistic question, an answer based on the document, and the judge's score.",
            "These files can go straight into a fine-tuning tool.",
        ],
    },
    {
        "id": "stop", "title": "Step 8 · Stop the services",
        "commands": [
            "lemonade unload",
            "Stop-Process -Name LemonadeServer, llama-server -ErrorAction SilentlyContinue",
            'Start-Sleep 2\ncurl.exe -s -m 3 http://127.0.0.1:13305/api/v1/health; "curl exit code: $LASTEXITCODE  (7 = connection refused)"\n'
            '"Lemonade processes still running: " + @(Get-Process LemonadeServer, llama-server -ErrorAction SilentlyContinue).Count\n'
            '"Listening on :13305 / :9000: " + @(netstat -ano | Select-String LISTENING | Select-String ":13305 ", ":9000 ").Count',
        ],
        "narration": [
            "Finally, let's shut everything down.",
            ("lemonade unload frees the models from memory, which also stops their backend processes.",
             "Lemonade unload frees the models from memory, which also stops their backend processes."),
            ("Then Stop-Process ends Lemonade Server itself. If you started Lemonade from the desktop app, you can also quit it from the system tray.",
             "Then Stop Process ends Lemonade Server itself. If you started Lemonade from the desktop app, you can also quit it from the system tray."),
            "To check: curl is refused again, and no Lemonade processes or ports remain.",
        ],
    },
    {
        "id": "outro", "kind": "card",
        "title": "That's the whole workflow",
        "subtitle": "Everything runs on your own hardware",
        "bullets": ["Start-Process LemonadeServer.exe", "lemonade load <model>",
                    "python generate.py configs\\<your_config>.json", "lemonade unload; Stop-Process -Name LemonadeServer"],
        "narration": [
            "That's the whole workflow: start Lemonade, check its ports, load the models, generate, inspect, and shut down.",
            "To make your own dataset, change the topics or documents in the config and run it again.",
            "Thanks for watching!",
        ],
    },
]
