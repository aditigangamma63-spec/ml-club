# Interactive ML Demo Robot (Pygame + Ollama)

Simple local demo app with a robot that:

1. Runs a scripted machine learning introduction with TTS.
2. Switches to interactive ML Q&A using local Ollama.
3. Moves to a final poster display on command or inactivity timeout.

## Features

- State-based flow: `idle`, `thinking`, `talking`, `final`.
- Scripted intro narration with robot animation sync.
- Interactive prompt in the same pygame window.
- Local model call through Ollama API (`/api/generate`).
- Out-of-scope questions redirected back to ML topics.
- Final poster trigger:
  - Type `poster` in the input box, or
  - Wait for inactivity timeout.

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure Ollama is installed and running locally.
4. Pull a model (example):

```bash
ollama pull llama3.2:3b
```

## Run

```bash
python main.py
```

## Controls

- Type in the console box and press `Enter` to submit.
- `poster` command moves to final display.
- `Esc` quits the app.
- In final state, `Esc` or `Q` exits.

## Notes

- Default Ollama endpoint: `http://localhost:11434/api/generate`
- Default model: `llama3.2:3b`
- Inactivity timeout default: 90 seconds

You can adjust these defaults in `Config` inside `main.py`.
