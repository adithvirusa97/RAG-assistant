from django.shortcuts import render
from django.http import JsonResponse,FileResponse
from django.core.files.storage import FileSystemStorage
from pathlib import Path
import hashlib
from django.views.decorators.http import require_POST
from .services import get_rag_search,document_exists_by_hash,ask_question, add_document,create_conversation,save_message,add_youtube_video,get_conversation_history
from .models import Conversation



PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"




def home(request):
    return render(request, "rag/chat.html")


@require_POST
def ask(request):
    question = request.POST.get("question", "").strip()
    conversation_id = request.POST.get("conversation_id")

    if not question:
        return JsonResponse(
            {"error": "Question cannot be empty"},
            status=400
        )

    try:
        
        if conversation_id:
            conversation = Conversation.objects.get(id=conversation_id)
        else:
            conversation = create_conversation()

        if conversation.title == "New Chat":
            conversation.title = question[:255]
            conversation.save(update_fields=["title", "updated_at"])


        save_message(
            conversation,
            "user",
            question
        )

        result = ask_question(question)

        answer_text = result["answer"]
        raw_sources = result["sources"]

        sources = []

        for item in raw_sources:
            source_path = item["source"]

            sources.append({
                "name": (
                    Path(source_path).name
                    if not source_path.startswith("http")
                    else source_path
                ),
                "details": (
                    f"Pages: {', '.join(map(str, item['pages']))}"
                    if item.get("pages")
                    else ""
                ),
                "doc_id": item.get("doc_id"),
                "url": (
                    source_path
                    if source_path.startswith("http")
                    else None
                )
            })

        save_message(
            conversation,
            "assistant",
            answer_text,
            sources
        )

        return JsonResponse({
            "conversation_id": conversation.id,
            "question": question,
            "answer": answer_text,
            "sources": sources
        })

    except Conversation.DoesNotExist:
        return JsonResponse(
            {"error": "Conversation not found"},
            status=404
        )

    except Exception as e:
        print(f"RAG error: {e}")

        return JsonResponse(
            {"error": "Something went wrong while processing your question"},
            status=500
        )

    
@require_POST
def upload_document(request):
    youtube_url = request.POST.get("youtube_url", "").strip()

    if youtube_url:
        try:
            result = add_youtube_video(youtube_url)

            if result["duplicate"]:
                return JsonResponse(result, status=409)

            return JsonResponse(result)

        except ValueError as e:
            return JsonResponse({
                "success": False,
                "error": str(e)
            }, status=400)

        except Exception as e:
            print(f"YouTube upload error: {e}")

            return JsonResponse({
                "success": False,
                "error": "Failed to process YouTube video"
            }, status=500)
    
    uploaded_file = request.FILES.get("file")

    if not uploaded_file:
        return JsonResponse(
            {"error": "Please select a file"},
            status=400
        )

    extension = Path(uploaded_file.name).suffix.lower()

    if extension not in [".pdf", ".txt"]:
        return JsonResponse(
            {"error": "Only PDF and TXT files are supported"},
            status=400
        )

    if uploaded_file.size > 10 * 1024 * 1024:
        return JsonResponse(
            {"error": "Maximum file size is 10 MB"},
            status=400
        )

    # Calculate file hash
    sha256 = hashlib.sha256()

    for chunk in uploaded_file.chunks():
        sha256.update(chunk)

    content_hash = sha256.hexdigest()
    uploaded_file.seek(0)

    # Check duplicate
    if document_exists_by_hash(content_hash):
        return JsonResponse({
            "success": False,
            "duplicate": True,
            "error": "This document has already been uploaded"
        }, status=409)

    upload_dir = Path(DATA_DIR) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    storage = FileSystemStorage(location=str(upload_dir))
    saved_name = storage.save(uploaded_file.name, uploaded_file)

    try:
        file_path = storage.path(saved_name)

        # Pass both arguments
        chunks_added = add_document(file_path, content_hash)

        return JsonResponse({
            "success": True,
            "message": "Document indexed successfully",
            "filename": saved_name,
            "chunks_added": chunks_added
        })

    except Exception as e:
        storage.delete(saved_name)
        print(f"Document upload error: {e}")

        return JsonResponse({
            "success": False,
            "error": "Failed to process document"
        }, status=500)
def list_documents(request):
    import datetime
    try:
        rag = get_rag_search()
        documents = rag.vectorstore.list_documents()
        
        return JsonResponse({
            "documents": documents
        })

    except Exception as e:
        print(f"Document listing error: {e}")
        return JsonResponse(
            {"error": "Failed to retrieve documents"},
            status=500
        )

@require_POST
def delete_document(request, doc_id):
    try:
        rag = get_rag_search()
        vectorstore = rag.vectorstore

        # Find the document before deleting it
        document = next(
            (
                doc for doc in vectorstore.list_documents()
                if doc["doc_id"] == doc_id
            ),
            None
        )

        if not document:
            return JsonResponse(
                {"error": "Document not found"},
                status=404
            )

        source = document["source"]
        chunks = document["chunks"]

        # Remove document chunks from FAISS
        deleted = vectorstore.delete_document(doc_id)

        if not deleted:
            return JsonResponse(
                {"error": "Failed to delete document"},
                status=500
            )

        # Delete physical file only if it is inside data/uploads/
        upload_dir = (Path(DATA_DIR) / "uploads").resolve()
        file_path = Path(source).resolve()

        if file_path.is_relative_to(upload_dir) and file_path.is_file():
            file_path.unlink()

        return JsonResponse({
            "success": True,
            "message": "Document deleted successfully",
            "doc_id": doc_id,
            "chunks_deleted": chunks
        })

    except Exception as e:
        print(f"Document deletion error: {e}")
        return JsonResponse(
            {"error": "Failed to delete document"},
            status=500
        )
    


def view_document(request, doc_id):
    rag = get_rag_search()
    documents = rag.vectorstore.list_documents()

    document = next(
        (doc for doc in documents if doc["doc_id"] == doc_id),
        None
    )

    if not document:
        return JsonResponse(
            {"error": "Document not found"},
            status=404
        )

    file_name = Path(document["source"]).name
    upload_dir = (Path(DATA_DIR) / "uploads").resolve()
    file_path = (upload_dir / file_name).resolve()
    if not file_path.is_relative_to(upload_dir) or not file_path.is_file():
        return JsonResponse(
            {"error": "Uploaded file is not available"},
            status=404
        )
    return FileResponse(
        open(file_path, "rb"),
        as_attachment=False,
        filename=file_path.name
    )


def create_new_conversation(request):
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    conversation = create_conversation()

    return JsonResponse({
        "id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at.isoformat()
    })


def list_conversations(request):
    conversations = Conversation.objects.all()

    return JsonResponse({
        "conversations": [
            {
                "id": conversation.id,
                "title": conversation.title,
                "updated_at": conversation.updated_at.isoformat()
            }
            for conversation in conversations
        ]
    })

def get_conversation(request, conversation_id):
    try:
        history = get_conversation_history(conversation_id)
        return JsonResponse(history)

    except Conversation.DoesNotExist:
        return JsonResponse(
            {"error": "Conversation not found"},
            status=404
        )


@require_POST
def delete_conversation(request, conversation_id):
    try:
        conversation = Conversation.objects.get(id=conversation_id)
        conversation.delete()

        return JsonResponse({
            "message": "Conversation deleted successfully"
        })

    except Conversation.DoesNotExist:
        return JsonResponse(
            {"error": "Conversation not found"},
            status=404
        )


@require_POST
def rename_conversation(request, conversation_id):
    try:
        conversation = Conversation.objects.get(id=conversation_id)

        title = request.POST.get("title", "").strip()

        if not title:
            return JsonResponse(
                {"error": "Title cannot be empty"},
                status=400
            )

        conversation.title = title[:255]
        conversation.save(update_fields=["title", "updated_at"])

        return JsonResponse({
            "message": "Conversation renamed successfully",
            "id": conversation.id,
            "title": conversation.title
        })

    except Conversation.DoesNotExist:
        return JsonResponse(
            {"error": "Conversation not found"},
            status=404
        )