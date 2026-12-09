# Import necessary libraries for data processing
from itertools import product

import pandas as pd
import os
import json
import importlib
from rdflib import Graph
schema_lookup = dict()
# Placeholder code for schema to be read from files and store in schema_lookup
schema_lookup = {
    # Your KGs
    "kwg": {
        "axiom": "../schemas/kwg/axiom.txt",
        "nen": "../schemas/kwg/nen.txt",
        "ttl": "../schemas/kwg/schema.ttl"
    },
    "kwg_lite": {
        "axiom": "../schemas/kwg_lite/axiom.txt",
        "nen": "../schemas/kwg_lite/nen.txt",
        "ttl": "../schemas/kwg_lite/schema.ttl"
    },
    "enslaved": {
        "axiom": "../schemas/enslaved/axiom.txt",
        "nen": "../schemas/enslaved/nen.txt",
        "ttl": "../schemas/enslaved/schema.ttl"
    },
    "enslaved_wiki": {
        "axiom": "../schemas/enslaved_wiki/axiom.txt",
        "nen": "../schemas/enslaved_wiki/nen.txt",
        "ttl": "../schemas/enslaved_wiki/schema.ttl"
    },
    "core_scholar_rich": {
        "axiom": "../schemas/core_scholar_rich/axiom.txt",
        "nen": "../schemas/core_scholar_rich/nen.txt",
        "ttl": "../schemas/core_scholar_rich/schema.ttl"
    },
    "core_scholar_shallow": {
        "axiom": "../schemas/core_scholar_shallow/axiom.txt",
        "nen": "../schemas/core_scholar_shallow/nen.txt",
        "ttl": "../schemas/core_scholar_shallow/schema.ttl"
    },

    "gbo": {
        "axiom": "../schemas/gbo/axiom.txt",
        "nen": "../schemas/gbo/nen.txt",
        "ttl": "../schemas/gbo/schema.ttl"
    },
    "gmo": {
        "axiom": "../schemas/gmo/axiom.txt",
        "nen": "../schemas/gmo/nen.txt",
        "ttl": "../schemas/gmo/schema.ttl"
    },
    "currkg": {
        "axiom": "../schemas/currkg/axiom.txt",
        "nen": "../schemas/currkg/nen.txt",
        "ttl": "../schemas/currkg/schema.ttl"
    }
}
def load_file_to_string(file_path):
  """Loads the content of a file into a string.

  Args:
    file_path: The path to the file.

  Returns:
    The content of the file as a string.
  """
  with open(file_path, "r", encoding="utf-8") as file:
    return file.read()

def fill_prompt_template(template_text, values_dict):
    for key, value in values_dict.items():
        template_text = template_text.replace(f"{{{key}}}", value)
    return template_text

def get_CQ_list(ids):
    """Given a list of IDs, returns the non-empty competency questions from their files."""
    cq_list = []
    for id in ids:
        cq_blob = load_file_to_string(f"../cqs/{id}.txt")
        questions = [line.strip() for line in cq_blob.splitlines() if line.strip()]
        cq_list.extend(questions)
    return cq_list

def minify_ttl(ttl_string: str) -> str:
    graph = Graph()
    graph.parse(data=ttl_string, format="turtle")

    minified = graph.serialize(format="turtle")

    # Remove unnecessary blank lines and whitespace
    return "\n".join(
        line.strip()
        for line in minified.splitlines()
        if line.strip()
    )

def build_kg_variation_context(ids, representations, schema_lookup=schema_lookup):
    blocks = []

    for kg_id in ids:
        if kg_id not in schema_lookup:
            print(f"KG-{kg_id} not found in schema lookup.")
            continue

        rep_blocks = []

        for rep in representations:
            rep_key = rep.lower()

            if rep_key not in schema_lookup[kg_id]:
                print(f"Representation '{rep}' not found for KG-{kg_id}.")
                continue

            file_name = schema_lookup[kg_id][rep_key]
            rep_content = load_file_to_string(file_name)
            if ".ttl" in file_name:
                rep_content = minify_ttl(rep_content)
            rep_blocks.append(rep_content)

        joined_rep_blocks = "\n\n".join(rep_blocks)
        blocks.append(f"KG-{kg_id} schema context:\n{joined_rep_blocks}")

    return "\n\n".join(blocks)

def load_prompt_module(task, prompt_type):
    module_name = f"prompts.{task}_{prompt_type}"
    prompt_module = importlib.import_module(module_name)
    prompt_module = importlib.reload(prompt_module)

    if not hasattr(prompt_module, "SYSTEM_PROMPT"):
        raise ValueError(f"{module_name} does not define SYSTEM_PROMPT")
    if not hasattr(prompt_module, "USER_PROMPT_TEMPLATE"):
        raise ValueError(f"{module_name} does not define USER_PROMPT_TEMPLATE")

    return prompt_module.SYSTEM_PROMPT, prompt_module.USER_PROMPT_TEMPLATE

experiment_setups = [
    # KG selection experiments
    # single schema
    # 0-shot
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_sel"},
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_sel"},
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_sel"},
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_sel"},

    # cot
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_sel"},
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_sel"},
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_sel"},
    {"kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", "consolidated_kgs"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_sel"},
    
    # multiple schemas
    # nen, 0-shot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    
    # axiom, 0-shot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"],"representations":["axiom"],"temperatures":[0.0, 1.0],"prompt_types":["0_shot"],"task":"kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    # ttl, 0-shot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    # axiom+nen, 0-shot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"],"representations":["nen", "axiom"],"temperatures":[0.0, 1.0],"prompt_types":["0_shot"],"task":"kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["0_shot"], "task": "kg_mul_sel"},

    # nen, cot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["nen"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    # axiom, cot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    # ttl, cot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["ttl"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    # axiom+nen, cot
    {"cq_ids": ["2bridge_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_currkg_kwg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_currkg_kwg"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_enslaved_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_enslaved_currkg"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_gmo_currkg"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_gmo_currkg"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_enslaved"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_enslaved"],"representations":["nen", "axiom"],"temperatures":[0.0, 1.0],"prompt_types":["cot"],"task":"kg_mul_sel"},
    {"cq_ids": ["2bridge_kwg_gmo"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["2bridge_kwg_gmo"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},

    {"cq_ids": ["3bridge_enslaved_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_enslaved_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_gmo_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_gmo_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_currkg_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_currkg_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_enslaved_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_enslaved_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
    {"cq_ids": ["3bridge_kwg_gmo_core_scholar"], "kg_ids": ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich"], "prompt_asset_ids": ["3bridge_kwg_gmo_core_scholar"], "representations": ["nen", "axiom"], "temperatures": [0.0, 1.0], "prompt_types": ["cot"], "task": "kg_mul_sel"},
]   

import random
PROMPT_ASSET_DIR = "../prompt_assets"

def load_prompt_asset(task, kg_id, allow_default=True):
    asset_path = os.path.join(PROMPT_ASSET_DIR, task, f"{kg_id}.json")
    if not os.path.exists(asset_path):
        if not allow_default:
            raise FileNotFoundError(f"Prompt asset not found: {asset_path}")
        asset_path = os.path.join(PROMPT_ASSET_DIR, task, "default.json")

    if os.environ.get("DEBUG_PROMPT_ASSETS"):
        print(f"Loaded prompt asset: task={task} id={kg_id} path={asset_path}")
    with open(asset_path, "r", encoding="utf-8") as file:
        return json.load(file)

def format_kg_selection_examples(examples):
    formatted_examples = []
    for index, example in enumerate(examples, start=1):
        formatted_examples.append(
            f"Example {index}:\n"
            f"Competency Question: {example['cq']}\n"
            f"Answer: {example['answer']}"
        )

    return "\n\n".join(formatted_examples)

def format_sparql_examples(examples):
    formatted_examples = []
    for index, example in enumerate(examples, start=1):
        formatted_examples.append(
            f"Example {index}:\n"
            f"Competency Question: {example['cq']}\n"
            f"Answer: {example['query']}"
        )

    return "\n\n".join(formatted_examples)

def build_reasoning_example(example, answer_key, format_reasoning_list=False):
    reasoning = example["reasoning"]
    if format_reasoning_list and isinstance(reasoning, list):
        reasoning = "\n".join(f"- {step}" for step in reasoning)

    return (
        "Example 1:\n"
        f"Competency Question: {example['cq']}\n"
        f"Reasoning: {reasoning}\n"
        f"Answer: {example[answer_key]}"
    )

def load_prompt_support(task, kg_ids, prompt_asset_ids=None):
    asset_ids = prompt_asset_ids or kg_ids
    allow_default_asset = prompt_asset_ids is None
    assets = [load_prompt_asset(task, asset_id, allow_default=allow_default_asset) for asset_id in asset_ids]
    default_asset = load_prompt_asset(task, "default")
    random_asset_index = random.randint(0, len(assets) - 1) if assets else None

    reasoning_steps = assets[random_asset_index].get("reasoning_steps") or default_asset.get("reasoning_steps", [])

    if task in ("kg_sel", "kg_mul_sel"):
        few_shot_examples = []
        for asset in assets:
            few_shot_examples.extend(asset.get("few_shot_examples", []))

        if not few_shot_examples:
            few_shot_examples = default_asset.get("few_shot_examples", [])
        
        random.shuffle(few_shot_examples)  # Randomize the order of few-shot examples
        few_shot_examples = few_shot_examples[:5]  # Limit to 5 examples for prompt

        reasoning_asset = assets[random_asset_index] if assets else default_asset
        reasoning_example = build_reasoning_example(
            reasoning_asset.get("reasoning_example", default_asset.get("reasoning_example", {})),
            "answer",
            format_reasoning_list=(task == "kg_mul_sel"),
        )

        return {
            "few_shot_examples": format_kg_selection_examples(few_shot_examples),
            "reasoning_steps": "\n".join(reasoning_steps),
            "reasoning_example": reasoning_example,
        }

    if task == "sparql":
        asset = assets[0] if assets else default_asset
        few_shot_examples = asset.get("few_shot_examples") or default_asset.get("few_shot_examples", [])
        reasoning_example = build_reasoning_example(
            asset.get("reasoning_example", default_asset.get("reasoning_example", {})),
            "query",
        )

        return {
            "few_shot_examples": format_sparql_examples(few_shot_examples),
            "reasoning_steps": "\n".join(reasoning_steps),
            "reasoning_example": reasoning_example,
        }

    raise ValueError(f"Unsupported task: {task}")

# Placeholder code for local model with ollama interface - replace with actual implementation when available
from ollama_interface import chat_with_model

def interact_with_agent(model_name, system_message, user_prompt, temperature):
    """Interacts with a model agent using system and user prompts."""
    
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt}
    ]

    response = chat_with_model(
        model_name=model_name,
        messages=messages,
        options = {
            "temperature": temperature,
        }
    )
    return response,response["message"]["content"]

models_to_run = ["mistral-small-4-final:latest"]

results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

for setup in experiment_setups:
    cq_ids = setup.get("cq_ids", setup["kg_ids"])
    kg_ids = setup["kg_ids"]
    representations = setup["representations"]
    temperatures = setup["temperatures"]
    prompt_types = setup["prompt_types"]
    task = setup["task"]
    prompt_asset_ids = setup.get("prompt_asset_ids")
    if prompt_asset_ids is None and task == "kg_mul_sel":
        prompt_asset_ids = cq_ids

    print("-" * 100)

    # Load CQs once per setup
    cqs = get_CQ_list(cq_ids)

    # Build schema context once per setup
    schema_context = build_kg_variation_context(ids=kg_ids, representations=representations, schema_lookup=schema_lookup)
    prompt_support = load_prompt_support(task, kg_ids, prompt_asset_ids=prompt_asset_ids)

    for prompt_type, temperature, model in product(prompt_types, temperatures, models_to_run):
        print("-" * 100)
        print(f"Running setup task={task} | prompt_type={prompt_type} | temp={temperature} | model={model}")

        try:
            system_prompt, user_prompt_template = load_prompt_module(task, prompt_type)
            cq_model_results = []

            for cq in cqs:
                if task in ("kg_sel", "kg_mul_sel"):
                    input_data = {
                        "Insert_CQ_here": cq,
                        "Insert_schemas_here": schema_context,
                    }

                    if prompt_type == "few_shot":
                        input_data["Insert_examples_here"] = prompt_support["few_shot_examples"]
                    elif prompt_type == "cot":
                        input_data["Insert_reasoning_here"] = prompt_support["reasoning_steps"]
                        input_data["Insert_reasoning_example_here"] = prompt_support["reasoning_example"]

                elif task == "sparql":
                    input_data = {
                        "Insert_CQ_here": cq,
                        "Insert_schema_here": schema_context,
                    }

                    if prompt_type == "few_shot":
                        input_data["Insert_examples_here"] = prompt_support["few_shot_examples"]
                    elif prompt_type == "cot":
                        input_data["Insert_reasoning_here"] = prompt_support["reasoning_steps"]
                        input_data["Insert_reasoning_example_here"] = prompt_support["reasoning_example"]
                else:
                    raise ValueError(f"Unsupported task: {task}")

                filled_prompt = fill_prompt_template(user_prompt_template, input_data)

                model_analysis_raw, model_analysis_result = interact_with_agent(
                    model_name=model,
                    system_message=system_prompt,
                    user_prompt=filled_prompt,
                    temperature=temperature
                )

                cq_model_results.append({
                    "Task": task,
                    "Model": model,
                    "Prompt_Type": prompt_type,
                    "Temperature": temperature,
                    "KG_IDs": ", ".join(kg_ids),
                    "Representations": ", ".join(representations),
                    "CQ": cq,
                    "User_Prompt": filled_prompt,
                    "Analysis_Result": model_analysis_result,
                    "Analysis_Raw": str(model_analysis_raw),
                })

            df = pd.DataFrame(cq_model_results)


            file_name = (
                f"{task}"
                f"__cq-{'-'.join(cq_ids)}"
                f"__kg-{'-'.join(kg_ids)}"
                f"__rep-{'-'.join(representations)}"
                f"__{prompt_type}"
                f"__{temperature}"
                f"__model-{model.replace(':','-')}.xlsx"
            )
            

            excel_file_path = os.path.join(results_dir, file_name)
            # print(filled_prompt, file=open(f'{excel_file_path}.txt', 'w'))
            df.to_excel(excel_file_path, index=False)

            # Save as JSONL (one JSON object per line)
            jsonl_file_path = os.path.join(results_dir, file_name.replace(".xlsx", ".jsonl"))
            
            df.to_json(jsonl_file_path, orient="records", lines=True, force_ascii=False)
            
            print(f"Saved: {excel_file_path}")
            print(f"Saved: {jsonl_file_path}")

        except Exception as e:
            print( f"task={task} | prompt_type={prompt_type} | temp={temperature} | model={model} | error={e}")