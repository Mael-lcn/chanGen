import os

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))


def resolve_default_path(rel_path: str) -> str:
    """
    Résout de manière transparente les chemins relatifs par défaut (`../datasets/...`,
    `../checkpoints/...`, `../output/...`) aussi bien lorsque `chanGen` est exécuté
    en dépôt standalone (`/prat/chanGen`) qu'en sous-module Git (`/prat/prat/chanGen`).
    """
    if not rel_path or os.path.isabs(rel_path) or os.path.exists(rel_path):
        return rel_path
    norm = os.path.normpath(rel_path)
    parts = norm.split(os.sep)
    if len(parts) >= 2 and parts[0] == "..":
        top_standalone = os.path.join("..", parts[1])
        top_submodule = os.path.join("..", "..", parts[1])
        if (not os.path.exists(top_standalone)) and os.path.exists(top_submodule):
            return os.path.join("..", rel_path)
    return rel_path
