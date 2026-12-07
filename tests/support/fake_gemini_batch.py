"""Offline Gemini file and job endpoints for SugarCube lifecycle tests."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace


class FakeGeminiBatch:
    def __init__(self):
        self.files = SimpleNamespace(upload=self.upload, download=self.download)
        self.batches = SimpleNamespace(create=self.create, get=self.get, list=self.list)
        self.inputs = {}
        self.jobs = {}
        self.outputs = {}
        self.lose_receipt = False
        self.hide_jobs = False
        self.create_calls = 0
        self.poll_calls = 0
        self.download_calls = 0

    def upload(self, *, file, config):
        name = f"files/input-{len(self.inputs) + 1}"
        self.inputs[name] = Path(file).read_bytes()
        return SimpleNamespace(name=name, display_name=config.display_name)

    def create(self, *, model, src, config):
        self.create_calls += 1
        name = f"batches/job-{self.create_calls}"
        job = SimpleNamespace(name=name, display_name=config["display_name"], model=model,
                              src=SimpleNamespace(file_name=src), state="JOB_STATE_RUNNING", dest=None)
        self.jobs[name] = job
        if self.lose_receipt:
            self.lose_receipt = False
            raise TimeoutError("fake connection lost after create")
        return deepcopy(job)

    def get(self, *, name):
        self.poll_calls += 1
        return deepcopy(self.jobs[name])

    def list(self):
        return iter(() if self.hide_jobs else deepcopy(list(self.jobs.values())))

    def download(self, *, file):
        self.download_calls += 1
        return self.outputs[file]

    def complete(self, name, *, transform=None, translate=None):
        job = self.jobs[name]
        rows = []
        for line in self.inputs[job.src.file_name].splitlines():
            request = json.loads(line)
            prompt = json.loads(request["request"]["contents"][0]["parts"][0]["text"])
            wanted = set(prompt["expected_ids"])
            targets = prompt["targets"] if "targets" in prompt else prompt["texts"]
            translated = {"translations": [
                {"id": row["occurrence_id"], "translation": translate(row) if translate else "译文 " + row["text"]}
                for row in targets if row["occurrence_id"] in wanted
            ]}
            row = {"key": request["key"], "response": {
                "candidates": [{"content": {"parts": [{"text": json.dumps(translated, ensure_ascii=False)}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 37, "candidatesTokenCount": 5, "totalTokenCount": 42},
            }}
            rows.append(row)
        if transform:
            rows = transform(rows)
        content = "".join(json.dumps(row, ensure_ascii=False) + "\r\n" for row in rows).encode("utf-8")
        file = name.replace("batches/", "files/result-")
        self.outputs[file] = content
        job.state = "JOB_STATE_SUCCEEDED"
        job.dest = SimpleNamespace(file_name=file)
        return content
