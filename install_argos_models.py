import argostranslate.package
import os

model_path = os.path.join(os.path.dirname(__file__), "translate-en_fr-1_9.argosmodel")

argostranslate.package.install_from_path(model_path)

print("Modèle installé avec succès.")
