"""Command-line entry points for feature-based and image-based retrieval."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .core import Gallery, QueryFeatures, retrieve
from .demo import demo_manifest
from .metrics import mean_average_precision_at_k, mean_recall_at_k
from .skills import BUILTIN_SKILLS


FEATURE_FORMAT = "skillcir.features.v1"
IMAGE_FORMAT = "skillcir.images.v1"


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _rows(value, label):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty list")
    return value


def _queries(manifest):
    rows = _rows(manifest.get("queries"), "queries")
    seen = set()
    for row in rows:
        _mapping(row, "query")
        qid = _string(row.get("id"), "query.id")
        if qid in seen:
            raise ValueError("query IDs must be unique")
        seen.add(qid)
        names = row.get("active_skills", ["TextSkill"])
        if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
            raise ValueError("active_skills must be a list of skill names")
        if len(set(names)) != len(names) or any(n not in BUILTIN_SKILLS for n in names):
            raise ValueError("active_skills contains duplicate or unsupported skills")
    return rows


def rank_features(manifest, top_k=5, evaluate=False):
    """Rank explicit shared-space feature inputs; labels enter only evaluation."""
    _mapping(manifest, "manifest")
    if manifest.get("format") != FEATURE_FORMAT:
        raise ValueError(f"expected format {FEATURE_FORMAT}")
    encoder = _string(manifest.get("encoder"), "encoder")
    provenance = manifest.get("provenance", "user_features")
    if provenance not in ("synthetic_demo", "user_features", "open_clip"):
        raise ValueError("unsupported provenance")
    g = _mapping(manifest.get("gallery"), "gallery")
    gallery = Gallery(g.get("ids"), g.get("features"), encoder=encoder)
    output = {"format": "skillcir.results.v1", "implementation": "skillcir",
              "encoder": encoder, "provenance": provenance, "queries": []}
    rankings, labels = [], []
    for row in _queries(manifest):
        features = _mapping(row.get("features"), "query.features")
        if set(features).difference(("target", "instruction", "reference", "remove")):
            raise ValueError("query.features contains unsupported fields")
        query = QueryFeatures(**features)
        result = retrieve(gallery, query, row.get("active_skills"), top_k,
                          row.get("exclude_ids", ()))
        output["queries"].append({"id": row["id"], **result.to_dict()})
        if evaluate:
            gt = _rows(row.get("relevant_ids"), "relevant_ids (required with --evaluate)")
            if any(not isinstance(x, str) or x not in gallery.ids for x in gt):
                raise ValueError("every relevant_id must occur in gallery")
            if len(set(gt)) != len(gt):
                raise ValueError("relevant_ids must be unique")
            if set(gt).intersection(row.get("exclude_ids", ())):
                raise ValueError("relevant_ids cannot be excluded from retrieval")
            rankings.append([x.id for x in result.rankings])
            labels.append(gt)
    if evaluate:
        output["metrics"] = {
            f"recall_at_{top_k}": mean_recall_at_k(rankings, labels, top_k),
            f"map_at_{top_k}": mean_average_precision_at_k(rankings, labels, top_k),
        }
    if provenance == "synthetic_demo":
        output["evaluation_scope"] = "synthetic demo"
    return output


def image_features(manifest, base_dir, encoder):
    """Encode caller-supplied images and explicit plans; no planner API is called."""
    _mapping(manifest, "manifest")
    if manifest.get("format") != IMAGE_FORMAT:
        raise ValueError(f"expected format {IMAGE_FORMAT}")
    rows = _queries(manifest)
    gallery = _rows(manifest.get("gallery"), "gallery")
    ids, paths = [], []
    for item in gallery:
        _mapping(item, "gallery item")
        ids.append(_string(item.get("id"), "gallery id"))
        paths.append(str(Path(base_dir) / _string(item.get("path"), "gallery path")))
    if len(set(ids)) != len(ids):
        raise ValueError("gallery IDs must be unique")
    result = {"format": FEATURE_FORMAT, "encoder": encoder.encoder_id,
              "provenance": "open_clip", "gallery": {
                  "ids": ids, "features": encoder.encode_images(paths).tolist()}, "queries": []}
    for row in rows:
        target = _string(row.get("target_description"), "target_description")
        active = set(row.get("active_skills", ["TextSkill"])) | {"TextSkill"}
        fields = {"target": encoder.encode_texts([target])[0].tolist()}
        for skill, key, field in (("InstSkill", "instruction", "instruction"),
                                  ("EntityNeg", "removal_phrase", "remove")):
            if skill in active:
                text = _string(row.get(key), key)
                fields[field] = encoder.encode_texts([text])[0].tolist()
        if "RefSkill" in active:
            path = Path(base_dir) / _string(row.get("reference_image"), "reference_image")
            fields["reference"] = encoder.encode_images([str(path)])[0].tolist()
        query = {"id": row["id"], "features": fields,
                 "active_skills": row.get("active_skills", ["TextSkill"]),
                 "exclude_ids": row.get("exclude_ids", [])}
        if "relevant_ids" in row:
            query["relevant_ids"] = row["relevant_ids"]
        result["queries"].append(query)
    return result


def _read(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return data, hashlib.sha256(raw).hexdigest()


def _write(result, output, overwrite):
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(text, end="")
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("demo", "Run the offline synthetic feature demo"),
                            ("rank", "Rank your own shared-space features"),
                            ("images", "Encode real images with OpenCLIP and use supplied plans")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--top-k", type=int, default=3)
        cmd.add_argument("--evaluate", action="store_true")
        cmd.add_argument("--output")
        cmd.add_argument("--overwrite", action="store_true")
        if name != "demo":
            cmd.add_argument("--input", required=True)
        if name == "images":
            cmd.add_argument("--model-name", required=True)
            cmd.add_argument("--pretrained", required=True)
            cmd.add_argument("--device", default="cpu")
            cmd.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        if args.output and Path(args.output).exists() and not args.overwrite:
            raise ValueError("output exists; choose a new path or explicitly use --overwrite")
        if args.top_k < 1:
            raise ValueError("top-k must be positive")
        if args.command == "demo":
            manifest, digest = demo_manifest(), None
        else:
            manifest, digest = _read(args.input)
            _mapping(manifest, "manifest")
        if args.command == "images":
            if manifest.get("format") != IMAGE_FORMAT:
                raise ValueError(f"expected format {IMAGE_FORMAT}")
            _queries(manifest)
            from .encoders import OpenCLIPEncoder
            encoder = OpenCLIPEncoder(args.model_name, args.pretrained, args.device, args.batch_size)
            manifest = image_features(manifest, Path(args.input).resolve().parent, encoder)
        result = rank_features(manifest, args.top_k, args.evaluate)
        if digest:
            result["input_sha256"] = digest
        _write(result, args.output, args.overwrite)
    except (ValueError, TypeError, OSError, ImportError, RuntimeError, KeyError) as exc:
        print(f"skillcir: {exc}", file=sys.stderr)
        return 2
    return 0
