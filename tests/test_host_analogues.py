"""Installed ANNalog runs through the standard-library Host client."""

import base64
import csv
import hashlib
import io
import json
import os
import sys
import time

import pytest

pytest.importorskip("caddforge.host.conformance")
from caddforge.host.conformance import Client, check_descriptor, check_review


def test_analogue_resources(tmp_path):
    from cadd_ml.analogs.annalog_backend import ResolvedResources, verify_bundled
    from cadd_ml.analogs.portable import installed_generation

    fake = tmp_path / "model.pt"
    fake.write_bytes(b"not a checkpoint")
    with pytest.raises(RuntimeError):
        verify_bundled(ResolvedResources(fake, fake, "bundled"))
    for key in ("resources_dir", "checkpoint_path", "vocab_path"):
        with pytest.raises(ValueError, match="installed"):
            installed_generation({"generation": {key: str(fake)}})


def test_workbench_analogue_inputs(tmp_path):
    pytest.importorskip("caddforge_gui")
    from caddforge.gui import discover_gui_extensions
    from caddforge_gui.workbench import Workbench, GuiConfig

    wb = Workbench(
        GuiConfig(runs_root=tmp_path, registry_path=tmp_path / "jobs.db"),
        discover_gui_extensions(),
    )
    assert list(wb.descriptor("ml", "annalog")["backends"]) == ["local"]
    data = {"input_smiles": "CCO"}
    assert not wb.validate("ml", "annalog", data)[1]
    assert wb.validate(
        "ml", "annalog", dict(data, generation={"checkpoint_path": "untrusted.pt"})
    )[1]


def test_annalog_host(tmp_path):
    from cadd_ml.analogs.config import AnnalogConfig

    client = Client(
        sys.executable, dict(os.environ, CADDFORGE_HOST_ROOT=str(tmp_path / "host"))
    )
    tool = check_descriptor(client, "ml/annalog")
    if not __import__("importlib").util.find_spec("annalog"):
        assert (
            client.request(
                "review",
                tool=tool["id"],
                descriptor=tool["descriptor_fingerprint"],
                inputs={"seed": ["CCO"]},
            )["error"]
            == "planning_not_ready"
        )
        return

    def upload(text):
        data = text.encode()
        return [
            client.call(
                "upload",
                suffix=".csv",
                data=base64.b64encode(data).decode(),
                sha256=hashlib.sha256(data).hexdigest(),
            )["handle"]
        ]

    def execute(key, inputs, settings):
        normalized = AnnalogConfig(input_smiles="CCO", **settings).model_dump(
            mode="json", include=set(settings)
        )
        review = check_review(client, tool, inputs, settings, normalized=normalized)
        job = client.call(
            "submit",
            key=key,
            review=review["review"],
            fingerprint=review["fingerprint"],
        )["job"]
        for _ in range(40):
            status = client.call("status", job=job)["status"]
            if status in ("FAILED", "COMPLETED"):
                break
            time.sleep(0.5)
        data = client.call("results", job=job)
        assert status == "COMPLETED", data["rows"]
        result = {}
        for row in data["rows"]:
            if row["kind"] == "artifact" and row["available"]:
                asset = row["asset"]
                raw = base64.b64decode(
                    client.call("download", handle=asset["handle"])["data"]
                )
                assert hashlib.sha256(raw).hexdigest() == asset["sha256"]
                result[row["name"]] = raw
        return result

    seed = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    settings = dict(
        mode="close",
        closeness={"enforce": False},
        targets={"target_molecules": 2, "max_rounds": 1},
        generation={"device": "cpu", "method": "beam", "generation_number": 50},
        output={"write_sdf": True},
    )
    inputs = {
        "seeds": upload(f"id,smiles\na,{seed}\nb,{seed}\n"),
        "exclude_file": upload("smiles\nCCO\n"),
    }
    data = execute("repeat", inputs, settings)
    provenance = json.loads(data["provenance"])
    assert [s["seed_id"] for s in provenance["seeds"]] == ["a", "b"]
    assert provenance["excluded"] == 1
    assert all(
        len(provenance["model"][key]) == 64
        for key in ("checkpoint_sha256", "vocabulary_sha256")
    )
    products = list(
        csv.DictReader(io.StringIO(data["analogs_table"].decode()), delimiter="\t")
    )
    assert {row["seed_id"] for row in products} == {"a", "b"}
    from rdkit import Chem

    mols = list(Chem.ForwardSDMolSupplier(io.BytesIO(data["analogs_sdf"])))
    assert len(mols) == len(products) == len(data["analogs_smi"].splitlines())
    for mol, row, line in zip(
        mols, products, data["analogs_smi"].decode().splitlines()
    ):
        assert not mol.GetConformer().Is3D()
        assert mol.GetProp("_Name") == f"{row['seed_id']}:{row['rank']}"
        assert line.split("\t") == [row["generated_smiles"], mol.GetProp("_Name")]
    settings.update(size={"min_heavy_atoms": 70}, output={})
    empty = execute("empty", {"seed": [seed]}, settings)
    assert empty["analogs_smi"] == b""
    assert len(empty["analogs_table"].splitlines()) == 1
    assert len(empty["rejected_table"].splitlines()) > 1
