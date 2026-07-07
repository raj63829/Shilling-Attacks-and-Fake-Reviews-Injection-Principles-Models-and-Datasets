from django.db import models
from django.contrib.auth.models import User


class Dataset(models.Model):
    name = models.CharField(max_length=255)
    file_path = models.CharField(max_length=500)
    num_rows = models.IntegerField(default=0)
    num_columns = models.IntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class TrainingRun(models.Model):
    TARGET_CHOICES = [
        ('is_fake_review', 'Fake Review Detection'),
        ('is_shilling_attack', 'Shilling Attack Detection'),
        ('attack_type', 'Attack Type Classification'),
    ]

    target = models.CharField(max_length=50, choices=TARGET_CHOICES)
    trained_at = models.DateTimeField(auto_now_add=True)
    triggered_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    notes = models.TextField(blank=True, default='')

    def __str__(self):
        return f"{self.target} @ {self.trained_at:%Y-%m-%d %H:%M}"


class ModelMetric(models.Model):
    training_run = models.ForeignKey(TrainingRun, on_delete=models.CASCADE, related_name='metrics')
    model_name = models.CharField(max_length=50)  # RandomForest, SVM, XGBoost
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    confusion_matrix_json = models.TextField()  # JSON-encoded matrix
    training_time_seconds = models.FloatField(default=0)
    is_best = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.model_name} - {self.training_run.target}"


class PredictionHistory(models.Model):
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    review_text = models.TextField()
    rating = models.IntegerField()
    review_length = models.IntegerField()
    sentiment_score = models.FloatField()
    verified_purchase = models.CharField(max_length=10)
    helpful_votes = models.IntegerField()
    account_age_days = models.IntegerField()
    total_reviews_by_user = models.IntegerField()
    avg_user_rating = models.FloatField()
    review_similarity_score = models.FloatField()

    predicted_is_fake = models.IntegerField(null=True, blank=True)
    predicted_is_shilling = models.IntegerField(null=True, blank=True)
    predicted_attack_type = models.CharField(max_length=30, blank=True, default='')
    model_used = models.CharField(max_length=50, default='RandomForest')
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction #{self.id} - {self.predicted_attack_type or 'pending'}"

    class Meta:
        ordering = ['-created_at']
