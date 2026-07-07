from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('register/', views.register_view, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),

    path('dashboard/', views.dashboard, name='dashboard'),
    path('dataset/', views.dataset_overview, name='dataset_overview'),

    path('train/', views.train_page, name='train_page'),
    path('train/run/', views.train_model_action, name='train_model_action'),
    path('results/<int:run_id>/', views.training_results, name='training_results'),
    path('compare/', views.model_comparison, name='model_comparison'),

    path('predict/', views.predict_page, name='predict_page'),
    path('predict/run/', views.predict_action, name='predict_action'),
    path('predict/history/', views.prediction_history, name='prediction_history'),

    path('visualizations/', views.visualizations_page, name='visualizations_page'),

    # Admin Portal & Custom Modules
    path('admin-portal/', views.admin_portal, name='admin_portal'),
    path('admin-portal/toggle-staff/<int:user_id>/', views.toggle_staff, name='toggle_staff'),
    path('admin-portal/delete-user/<int:user_id>/', views.delete_user, name='delete_user'),
    path('admin-portal/create-user/', views.create_user_action, name='create_user_action'),
    path('admin-portal/upload-dataset/', views.upload_dataset_action, name='upload_dataset_action'),
    path('admin-portal/security-report/', views.security_report_view, name='security_report'),
    path('admin-portal/become-admin-demo/', views.become_admin_demo, name='become_admin_demo'),
]
