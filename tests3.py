import requests
import time
import sys
import uuid

pdf_url = "https://edutice.hal.science/edutice-00000862v1/document"
entreprise = "Entreprise_S3_Test"
API_URL = "http://localhost:8000"

print("📥 Envoi du PDF S3 pour résumé...\n")

response = requests.post(
    f"{API_URL}/summarize_from_url/",
    json={"url": pdf_url, "entreprise": entreprise}
)

if response.status_code == 200:
    data = response.json()
    job_id = data.get("job_id", "-")
    task_id = data.get("task_id")

    if data.get("mode") == "cache":
        print("✅ Résumé chargé depuis le cache.\n")
        print("📄 Résumé :\n")
        print(data.get("summary", "(Résumé manquant)"))
    else:
        print(f"🚀 Tâche Celery lancée : job_id={job_id} | task_id={task_id}")
        print("⏳ Attente du résumé global...\n")

        spinner = ["|", "/", "-", "\\"]
        i = 0
        while True:
            status_response = requests.get(f"{API_URL}/get_summarize_status/{task_id}/")
            status_data = status_response.json()

            if status_data["status"] == "completed":
                print("\n✅ Résumé généré.\n")
                print("📄 Résumé :\n")
                print(status_data.get("summary", "(Résumé vide)"))
                break
            elif status_data["status"] == "failed":
                print("\n❌ Erreur durant le traitement :", status_data.get("error"))
                sys.exit(1)
            else:
                sys.stdout.write(f"\r🔄 Statut actuel : {status_data['status']} {spinner[i % len(spinner)]}")
                sys.stdout.flush()
                i += 1
                time.sleep(1.5)

    print("\n🗨️ Tu peux maintenant poser des questions à l'IA sur le document. Tape 'exit' pour quitter.\n")

while True:
    question = input("❓ Ta question : ").strip()
    if question.lower() in ["exit", "quit"]:
        print("👋 Fin du test.")
        break
    if not question:
        continue

    ask_response = requests.post(
        f"{API_URL}/ask_from_url/",
        json={
            "question": question,
            "job_id": job_id,
            "entreprise": entreprise,
        }
    )

    if ask_response.status_code == 200:
        answer = ask_response.json().get("answer", "(Pas de réponse)")
        print("\n🤖 Réponse IA :\n")
        print(answer)
    else:
        print(f"\n❌ Erreur lors de l'appel à /ask/ : HTTP {ask_response.status_code}")
        print(ask_response.text)

