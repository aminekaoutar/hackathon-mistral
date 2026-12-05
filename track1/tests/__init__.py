"""Tests hors reseau : forcer le mode mock et desactiver Mistral avant tout import."""
import os

# .env est lu a l importation de llm.py et ch.py ; ces valeurs gagnent (setdefault).
os.environ["TRACK1_SOURCE"] = "mock"
os.environ["MISTRAL_API_KEY"] = ""
