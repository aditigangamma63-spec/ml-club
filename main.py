import math
import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import pygame
import requests
import pyttsx3


class RobotState(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    TALKING = "talking"
    FINAL = "final"


@dataclass
class Config:
    width: int = 1000
    height: int = 640
    fps: int = 60
    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "llama3.2:3b"
    inactivity_seconds: int = 90


class Speaker:
    """Thread-safe text-to-speech wrapper with blocking speak call."""

    def __init__(self) -> None:
        self._engine = pyttsx3.init()
        self._lock = threading.Lock()
        self._engine.setProperty("rate", 175)

    def speak(self, text: str) -> None:
        with self._lock:
            self._engine.say(text)
            self._engine.runAndWait()


class OllamaClient:
    def __init__(self, url: str, model: str) -> None:
        self.url = url
        self.model = model

    def ask_ml_only(self, prompt: str) -> str:
        system = (
            "You are a concise machine learning demo assistant. "
            "Only answer machine learning topics (ML, AI models, data, training, evaluation). "
            "If question is out of scope, politely redirect to ML in one short sentence. "
            "Keep replies under 3 short sentences."
        )
        payload = {
            "model": self.model,
            "stream": False,
            "prompt": f"System: {system}\nUser: {prompt}\nAssistant:",
        }
        try:
            response = requests.post(self.url, json=payload, timeout=40)
            response.raise_for_status()
            data = response.json()
            text = data.get("response", "").strip()
            if text:
                return text
            return "I can answer concise machine learning questions. Please ask one."
        except requests.RequestException:
            return (
                "I cannot reach the local Ollama server right now. "
                "Please confirm Ollama is running and try again."
            )


class RobotDemo:
    def __init__(self, config: Config) -> None:
        pygame.init()
        pygame.display.set_caption("ML Demo Robot")
        self.cfg = config
        self.screen = pygame.display.set_mode((self.cfg.width, self.cfg.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 22)
        self.small_font = pygame.font.SysFont("consolas", 18)
        self.big_font = pygame.font.SysFont("consolas", 34, bold=True)

        self.state = RobotState.IDLE
        self.running = True
        self.script_index = 0
        self.last_user_activity = time.time()
        self.last_spoken_text = ""
        self.current_prompt = ""

        self.input_text = ""
        self.messages: List[Tuple[str, str]] = []
        self.events_queue: "queue.Queue[Tuple[str, Optional[str]]]" = queue.Queue()

        self.speaker = Speaker()
        self.ollama = OllamaClient(self.cfg.ollama_url, self.cfg.ollama_model)

        self.presentation_script = [
            "Hello. I am your machine learning demo robot.",
            "This project explains core ideas of machine learning in a simple way.",
            "Machine learning means training models on data so they can make predictions.",
            "We evaluate models with metrics like accuracy, precision, recall, and loss.",
            "After this short intro, you can ask me machine learning questions live.",
        ]

    def run(self) -> None:
        self._start_scripted_mode()
        while self.running:
            self._handle_events()
            self._handle_async_events()
            self._check_inactivity_timeout()
            self._draw()
            pygame.display.flip()
            self.clock.tick(self.cfg.fps)
        pygame.quit()

    def _start_scripted_mode(self) -> None:
        self.messages.append(("system", "Scripted presentation started."))
        self._speak_next_script_line()

    def _speak_next_script_line(self) -> None:
        if self.script_index >= len(self.presentation_script):
            self.messages.append(
                ("system", "Interactive mode active. Ask ML questions, or type: poster")
            )
            self.state = RobotState.IDLE
            return
        line = self.presentation_script[self.script_index]
        self.script_index += 1
        self._speak_async(line, scripted=True)

    def _speak_async(self, text: str, scripted: bool = False) -> None:
        def worker() -> None:
            self.events_queue.put(("speech_started", text))
            self.speaker.speak(text)
            if scripted:
                self.events_queue.put(("script_line_done", None))
            else:
                self.events_queue.put(("speech_done", None))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    def _query_ollama_async(self, user_text: str) -> None:
        def worker() -> None:
            self.events_queue.put(("thinking_started", None))
            reply = self.ollama.ask_ml_only(user_text)
            self.events_queue.put(("model_reply", reply))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN and self.state != RobotState.FINAL:
                self.last_user_activity = time.time()
                if event.key == pygame.K_RETURN:
                    self._submit_input()
                elif event.key == pygame.K_BACKSPACE:
                    self.input_text = self.input_text[:-1]
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
                else:
                    if event.unicode.isprintable():
                        self.input_text += event.unicode
            elif event.type == pygame.KEYDOWN and self.state == RobotState.FINAL:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    self.running = False

    def _submit_input(self) -> None:
        text = self.input_text.strip()
        self.input_text = ""
        if not text:
            return

        self.messages.append(("you", text))
        lower = text.lower()
        if lower in {"poster", "show poster", "final", "done"}:
            self._go_to_final_state()
            return

        if self.script_index < len(self.presentation_script):
            self.messages.append(("system", "Please wait for scripted intro to finish."))
            return

        self._query_ollama_async(text)

    def _handle_async_events(self) -> None:
        while True:
            try:
                kind, payload = self.events_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "speech_started":
                self.state = RobotState.TALKING
                self.last_spoken_text = payload or ""
            elif kind == "speech_done":
                self.state = RobotState.IDLE
            elif kind == "script_line_done":
                self.state = RobotState.IDLE
                self._speak_next_script_line()
            elif kind == "thinking_started":
                self.state = RobotState.THINKING
            elif kind == "model_reply":
                reply = payload or "I did not generate a response."
                self.messages.append(("robot", reply))
                self._speak_async(reply, scripted=False)

    def _check_inactivity_timeout(self) -> None:
        if self.state == RobotState.FINAL:
            return
        if self.script_index < len(self.presentation_script):
            return
        idle_time = time.time() - self.last_user_activity
        if idle_time >= self.cfg.inactivity_seconds:
            self._go_to_final_state()

    def _go_to_final_state(self) -> None:
        self.state = RobotState.FINAL
        self.messages.append(("system", "Final display activated: innovation poster."))

    def _draw(self) -> None:
        self.screen.fill((18, 22, 34))
        if self.state == RobotState.FINAL:
            self._draw_poster()
            return
        self._draw_robot()
        self._draw_ui()

    def _draw_robot(self) -> None:
        cx, cy = 280, 300
        pulse = 8 * math.sin(time.time() * 5)

        if self.state == RobotState.IDLE:
            body = (100, 170, 255)
            eye = (230, 245, 255)
        elif self.state == RobotState.THINKING:
            body = (255, 200, 100)
            eye = (255, 250, 220)
        else:
            body = (150, 255, 170)
            eye = (240, 255, 240)

        pygame.draw.circle(self.screen, body, (cx, cy), 90)
        pygame.draw.rect(self.screen, body, (cx - 70, cy + 80, 140, 120), border_radius=25)
        pygame.draw.circle(self.screen, eye, (cx - 28, cy - 20), 14)
        pygame.draw.circle(self.screen, eye, (cx + 28, cy - 20), 14)
        pygame.draw.circle(self.screen, (30, 30, 30), (cx - 28, cy - 20), 5)
        pygame.draw.circle(self.screen, (30, 30, 30), (cx + 28, cy - 20), 5)

        if self.state == RobotState.TALKING:
            mouth_h = 10 + int(abs(pulse))
            pygame.draw.ellipse(self.screen, (30, 30, 30), (cx - 24, cy + 18, 48, mouth_h))
        elif self.state == RobotState.THINKING:
            pygame.draw.arc(self.screen, (30, 30, 30), (cx - 26, cy + 14, 52, 22), 0, math.pi, 3)
            for i in range(3):
                r = 6 + i * 4
                pygame.draw.circle(self.screen, (255, 220, 140), (cx + 110, cy - 80), r, 1)
        else:
            pygame.draw.arc(self.screen, (30, 30, 30), (cx - 24, cy + 12, 48, 26), 0, math.pi, 3)

        label = f"STATE: {self.state.value.upper()}"
        state_surf = self.small_font.render(label, True, (220, 230, 255))
        self.screen.blit(state_surf, (200, 500))

    def _draw_ui(self) -> None:
        pygame.draw.rect(self.screen, (28, 34, 50), (520, 40, 440, 560), border_radius=14)
        title = self.big_font.render("ML Demo Console", True, (220, 235, 255))
        self.screen.blit(title, (540, 60))

        tip = self.small_font.render(
            "Enter: submit | poster: show final display | Esc: quit",
            True,
            (160, 185, 215),
        )
        self.screen.blit(tip, (540, 110))

        y = 150
        for role, msg in self.messages[-11:]:
            color = (185, 220, 255) if role == "robot" else (255, 210, 170)
            if role == "system":
                color = (180, 255, 190)
            text = f"{role}> {msg}"
            for line in self._wrap_text(text, 52):
                surf = self.small_font.render(line, True, color)
                self.screen.blit(surf, (540, y))
                y += 24

        pygame.draw.rect(self.screen, (44, 52, 74), (540, 548, 400, 40), border_radius=8)
        input_surface = self.small_font.render(f"> {self.input_text}", True, (235, 245, 255))
        self.screen.blit(input_surface, (550, 558))

    def _draw_poster(self) -> None:
        self.screen.fill((12, 16, 26))
        pygame.draw.rect(self.screen, (34, 44, 68), (80, 40, 840, 560), border_radius=18)
        title = self.big_font.render("Innovation Poster", True, (230, 240, 255))
        self.screen.blit(title, (360, 80))

        lines = [
            "Project: Interactive ML Demo Robot",
            "Pipeline: Pygame visuals + Ollama local API + Text-to-Speech",
            "Flow: Scripted Intro -> ML Q&A -> Final Poster",
            "Goal: Clean and reliable on-device demonstration",
            "",
            "Press ESC or Q to exit.",
        ]
        y = 170
        for line in lines:
            surf = self.font.render(line, True, (200, 220, 245))
            self.screen.blit(surf, (130, y))
            y += 52

    @staticmethod
    def _wrap_text(text: str, max_chars: int) -> List[str]:
        words = text.split()
        if not words:
            return [""]
        lines: List[str] = []
        current = words[0]
        for word in words[1:]:
            if len(current) + len(word) + 1 <= max_chars:
                current += " " + word
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines


if __name__ == "__main__":
    app = RobotDemo(Config())
    app.run()
