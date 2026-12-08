from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("ask/", views.ask, name="ask"),
    path("upload/", views.upload_document, name="upload"),
    path("documents/", views.list_documents, name="documents"),
    path("documents/<str:doc_id>/delete/",views.delete_document,name="delete_document"),
    path("documents/<str:doc_id>/view/", views.view_document, name="view_document"),
    path("conversations/", views.list_conversations, name="list_conversations"),
    path("conversations/new/", views.create_new_conversation, name="create_conversation"),
    path("conversations/<int:conversation_id>/",views.get_conversation,name="get_conversation"),
    path("conversations/<int:conversation_id>/delete/",views.delete_conversation,name="delete_conversation"),
    path("conversations/<int:conversation_id>/rename/",views.rename_conversation,name="rename_conversation"),
]