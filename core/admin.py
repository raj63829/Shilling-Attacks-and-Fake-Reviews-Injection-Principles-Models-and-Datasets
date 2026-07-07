from django.contrib import admin
from .models import Dataset, TrainingRun, ModelMetric, PredictionHistory


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ('name', 'num_rows', 'num_columns', 'uploaded_at')


@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ('target', 'trained_at', 'triggered_by')


@admin.register(ModelMetric)
class ModelMetricAdmin(admin.ModelAdmin):
    list_display = ('training_run', 'model_name', 'accuracy', 'precision', 'recall', 'f1_score', 'is_best')


@admin.register(PredictionHistory)
class PredictionHistoryAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'rating', 'predicted_is_fake', 'predicted_is_shilling', 'predicted_attack_type', 'created_at')
