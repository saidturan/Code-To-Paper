import os
import sys

# Import the get_embeddings_model function from the project
from retriever import get_embeddings_model
from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings

def run_tests():
    # Senaryo 1
    print("Senaryo 1 Test Ediliyor: EMBEDDING_PROVIDER='huggingface'")
    os.environ["EMBEDDING_PROVIDER"] = "huggingface"
    model1 = get_embeddings_model()
    assert isinstance(model1, HuggingFaceEmbeddings), f"Senaryo 1 Basarisiz: {type(model1)}"
    print("✓ Senaryo 1 Basarili\n")

    # Senaryo 2 (Fallback)
    print("Senaryo 2 Test Ediliyor: EMBEDDING_PROVIDER silindi (Fallback)")
    os.environ.pop("EMBEDDING_PROVIDER", None)
    
    # Eger lokal .env dosyasinda ayarli degilse veya load_dotenv overrides kapaliysa
    # bu fallback degeri olan "huggingface"e donecektir.
    model2 = get_embeddings_model()
    assert isinstance(model2, HuggingFaceEmbeddings), f"Senaryo 2 Basarisiz: {type(model2)}"
    print("✓ Senaryo 2 Basarili\n")

    # Senaryo 3
    print("Senaryo 3 Test Ediliyor: EMBEDDING_PROVIDER='ollama'")
    os.environ["EMBEDDING_PROVIDER"] = "ollama"
    model3 = get_embeddings_model()
    assert isinstance(model3, OllamaEmbeddings), f"Senaryo 3 Basarisiz: {type(model3)}"
    print("✓ Senaryo 3 Basarili\n")

    print("✅ TÜM TESTLER BAŞARILI: Dinamik Şalter Kusursuz Çalışıyor!")

if __name__ == "__main__":
    run_tests()
