import json
import time

from django.contrib import messages
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.paginator import Paginator
from django.http import JsonResponse
from django.shortcuts import render, redirect, get_object_or_404
from django.views.decorators.http import require_POST

from .models import TrainingRun, ModelMetric, PredictionHistory, Dataset
from .ml import preprocessing, training, prediction, visualizations

TARGET_LABELS = {
    'is_fake_review': 'Fake Review Detection',
    'is_shilling_attack': 'Shilling Attack Detection',
    'attack_type': 'Attack Type Classification',
}
MODEL_NAMES = ['RandomForest', 'SVM', 'XGBoost']


# ----------------------------- Public pages -----------------------------

def home(request):
    return render(request, 'core/home.html')


def register_view(request):
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        confirm = request.POST.get('confirm_password', '')

        if not username or not password:
            messages.error(request, 'Username and password are required.')
            return render(request, 'core/register.html')
        if password != confirm:
            messages.error(request, 'Passwords do not match.')
            return render(request, 'core/register.html')
        if User.objects.filter(username=username).exists():
            messages.error(request, 'Username already taken.')
            return render(request, 'core/register.html')

        user = User.objects.create_user(username=username, email=email, password=password)
        login(request, user)
        messages.success(request, 'Account created successfully. Welcome!')
        return redirect('dashboard')

    return render(request, 'core/register.html')


def login_view(request):
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('dashboard')
        messages.error(request, 'Invalid username or password.')
    return render(request, 'core/login.html')


def logout_view(request):
    logout(request)
    return redirect('home')


# ----------------------------- Dashboard -----------------------------

@login_required
def dashboard(request):
    df = preprocessing.load_raw_dataset()
    dist = preprocessing.class_distribution(df)

    latest_runs = TrainingRun.objects.order_by('-trained_at')[:5]
    total_predictions = PredictionHistory.objects.count()
    models_trained = {t: training.models_exist_for_target(t) for t in TARGET_LABELS}

    pie_fake = visualizations.pie_chart_png(
        {'Genuine': dist['is_fake_review'].get(0, 0), 'Fake': dist['is_fake_review'].get(1, 0)},
        'Genuine vs Fake Reviews'
    )
    bar_attack_type = visualizations.bar_chart_png(
        dist['attack_type'], 'Attack Type Distribution', xlabel='Attack Type'
    )

    context = {
        'total_reviews': len(df),
        'total_predictions': total_predictions,
        'latest_runs': latest_runs,
        'models_trained': models_trained,
        'pie_fake': pie_fake,
        'bar_attack_type': bar_attack_type,
        'target_labels': TARGET_LABELS,
    }
    return render(request, 'core/dashboard.html', context)


# ----------------------------- Dataset -----------------------------

@login_required
def dataset_overview(request):
    df = preprocessing.load_raw_dataset()
    dist = preprocessing.class_distribution(df)

    pie_category = visualizations.pie_chart_png(dist['category'], 'Reviews by Category')
    bar_device = visualizations.bar_chart_png(dist['device_type'], 'Reviews by Device Type', xlabel='Device')
    pie_shilling = visualizations.pie_chart_png(
        {'Normal': dist['is_shilling_attack'].get(0, 0), 'Attack': dist['is_shilling_attack'].get(1, 0)},
        'Normal vs Shilling Attack'
    )

    # rating trend line (avg sentiment by rating)
    trend = df.groupby('rating')['sentiment_score'].mean().sort_index()
    line_sentiment = visualizations.line_chart_png(
        list(trend.index), list(trend.values),
        'Average Sentiment Score by Rating', xlabel='Rating', ylabel='Avg Sentiment'
    )

    context = {
        'num_rows': len(df),
        'num_cols': df.shape[1],
        'columns': list(df.columns),
        'sample_rows': df.head(10).to_dict('records'),
        'pie_category': pie_category,
        'bar_device': bar_device,
        'pie_shilling': pie_shilling,
        'line_sentiment': line_sentiment,
    }
    return render(request, 'core/dataset_overview.html', context)


# ----------------------------- Training -----------------------------

@login_required
def train_page(request):
    context = {
        'target_labels': TARGET_LABELS,
        'models_trained': {t: training.models_exist_for_target(t) for t in TARGET_LABELS},
    }
    return render(request, 'core/train.html', context)


@login_required
@require_POST
def train_model_action(request):
    """AJAX endpoint: trains all 3 models for the requested target."""
    target = request.POST.get('target')
    if target not in TARGET_LABELS:
        return JsonResponse({'error': 'Invalid target'}, status=400)

    sample_size = request.POST.get('sample_size')
    sample_size = int(sample_size) if sample_size else None

    result = training.train_all_models_for_target(target, sample_size=sample_size)

    run = TrainingRun.objects.create(target=target, triggered_by=request.user)
    for model_name, metrics in result['results'].items():
        ModelMetric.objects.create(
            training_run=run,
            model_name=model_name,
            accuracy=metrics['accuracy'],
            precision=metrics['precision'],
            recall=metrics['recall'],
            f1_score=metrics['f1_score'],
            confusion_matrix_json=json.dumps(metrics['confusion_matrix']),
            training_time_seconds=metrics['training_time_seconds'],
            is_best=(model_name == result['best_model']),
        )

    return JsonResponse({
        'success': True,
        'target': target,
        'run_id': run.id,
        'redirect_url': f'/results/{run.id}/',
    })


@login_required
def training_results(request, run_id):
    run = get_object_or_404(TrainingRun, id=run_id)
    metrics_qs = run.metrics.all()

    meta = training.load_meta(run.target)
    label_names = meta['label_names'] if meta else ['Class 0', 'Class 1']

    results_dict = {}
    cm_images = {}
    for m in metrics_qs:
        results_dict[m.model_name] = {
            'accuracy': m.accuracy,
            'precision': m.precision,
            'recall': m.recall,
            'f1_score': m.f1_score,
        }
        cm = json.loads(m.confusion_matrix_json)
        cm_images[m.model_name] = visualizations.confusion_matrix_png(cm, label_names)

    bar_png = visualizations.model_comparison_bar_png(results_dict)
    line_png = visualizations.model_comparison_line_png(results_dict)

    context = {
        'run': run,
        'target_label': TARGET_LABELS.get(run.target, run.target),
        'metrics_qs': metrics_qs,
        'cm_images': cm_images,
        'bar_png': bar_png,
        'line_png': line_png,
    }
    return render(request, 'core/training_results.html', context)


@login_required
def model_comparison(request):
    """Compare the most recent training run for each target."""
    comparisons = []
    for target, label in TARGET_LABELS.items():
        run = TrainingRun.objects.filter(target=target).order_by('-trained_at').first()
        if not run:
            comparisons.append({'target': target, 'label': label, 'run': None})
            continue

        metrics_qs = run.metrics.all()
        results_dict = {m.model_name: {
            'accuracy': m.accuracy, 'precision': m.precision,
            'recall': m.recall, 'f1_score': m.f1_score
        } for m in metrics_qs}

        bar_png = visualizations.model_comparison_bar_png(results_dict) if results_dict else None
        line_png = visualizations.model_comparison_line_png(results_dict) if results_dict else None

        comparisons.append({
            'target': target, 'label': label, 'run': run,
            'metrics_qs': metrics_qs, 'bar_png': bar_png, 'line_png': line_png,
        })

    return render(request, 'core/model_comparison.html', {'comparisons': comparisons})


# ----------------------------- Prediction -----------------------------

@login_required
def predict_page(request):
    any_trained = any(training.models_exist_for_target(t) for t in TARGET_LABELS)
    context = {'model_names': MODEL_NAMES, 'any_trained': any_trained}
    return render(request, 'core/predict.html', context)


@login_required
@require_POST
def predict_action(request):
    payload = {
        'review_text': request.POST.get('review_text', ''),
        'rating': request.POST.get('rating', 3),
        'review_length': request.POST.get('review_length') or len(request.POST.get('review_text', '')),
        'sentiment_score': request.POST.get('sentiment_score', 0.0),
        'verified_purchase': request.POST.get('verified_purchase', 'No'),
        'helpful_votes': request.POST.get('helpful_votes', 0),
        'account_age_days': request.POST.get('account_age_days', 365),
        'total_reviews_by_user': request.POST.get('total_reviews_by_user', 5),
        'avg_user_rating': request.POST.get('avg_user_rating', 3.5),
        'review_similarity_score': request.POST.get('review_similarity_score', 0.3),
    }
    model_name = request.POST.get('model_name', 'RandomForest')

    result = prediction.predict_single(payload, model_name=model_name)

    PredictionHistory.objects.create(
        user=request.user,
        review_text=payload['review_text'],
        rating=int(payload['rating']),
        review_length=int(payload['review_length']),
        sentiment_score=float(payload['sentiment_score']),
        verified_purchase=payload['verified_purchase'],
        helpful_votes=int(payload['helpful_votes']),
        account_age_days=int(payload['account_age_days']),
        total_reviews_by_user=int(payload['total_reviews_by_user']),
        avg_user_rating=float(payload['avg_user_rating']),
        review_similarity_score=float(payload['review_similarity_score']),
        predicted_is_fake=result['is_fake_review'],
        predicted_is_shilling=result['is_shilling_attack'],
        predicted_attack_type=result['attack_type'] or '',
        model_used=model_name,
    )

    return JsonResponse(result)


@login_required
def prediction_history(request):
    qs = PredictionHistory.objects.all()
    if not request.user.is_staff:
        qs = qs.filter(user=request.user)
    paginator = Paginator(qs, 15)
    page_obj = paginator.get_page(request.GET.get('page'))
    return render(request, 'core/prediction_history.html', {'page_obj': page_obj})


# ----------------------------- Visualization hub -----------------------------

@login_required
def visualizations_page(request):
    df = preprocessing.load_raw_dataset()
    dist = preprocessing.class_distribution(df)

    pie_fake = visualizations.pie_chart_png(
        {'Genuine': dist['is_fake_review'].get(0, 0), 'Fake': dist['is_fake_review'].get(1, 0)},
        'Genuine vs Fake Reviews'
    )
    pie_shilling = visualizations.pie_chart_png(
        {'Normal': dist['is_shilling_attack'].get(0, 0), 'Attack': dist['is_shilling_attack'].get(1, 0)},
        'Normal Users vs Shilling Attackers'
    )
    bar_attack_type = visualizations.bar_chart_png(dist['attack_type'], 'Attack Type Distribution', xlabel='Attack Type')
    bar_category = visualizations.bar_chart_png(dist['category'], 'Reviews by Product Category', xlabel='Category')

    trend = df.groupby('rating').size().sort_index()
    line_rating = visualizations.line_chart_png(
        list(trend.index), list(trend.values), 'Review Volume by Rating', xlabel='Rating', ylabel='Number of Reviews'
    )

    # Word clouds
    wordcloud_genuine = visualizations.wordcloud_png(df, 0)
    wordcloud_fake = visualizations.wordcloud_png(df, 1)

    context = {
        'pie_fake': pie_fake,
        'pie_shilling': pie_shilling,
        'bar_attack_type': bar_attack_type,
        'bar_category': bar_category,
        'line_rating': line_rating,
        'wordcloud_genuine': wordcloud_genuine,
        'wordcloud_fake': wordcloud_fake,
    }
    return render(request, 'core/visualizations.html', context)


# ----------------------------- Admin Portal & Custom Modules -----------------------------

@login_required
def admin_portal(request):
    if not request.user.is_staff:
        messages.warning(request, "Access restricted to Administrators. Use the demo button below to become an Admin.")
        return redirect('dashboard')

    # User management
    users = User.objects.all().order_by('-date_joined')

    # Dataset management
    datasets = Dataset.objects.all().order_by('-uploaded_at')
    active_dataset = Dataset.objects.first()

    # Seed default dataset info in DB if missing but present on disk
    if not active_dataset:
        from pathlib import Path
        default_path = Path(settings.MEDIA_ROOT) / 'datasets' / 'Shilling_Attack_Fake_Review_Dataset_50000.csv'
        if default_path.exists():
            try:
                import pandas as pd
                df = pd.read_csv(default_path)
                active_dataset = Dataset.objects.create(
                    name='Shilling_Attack_Fake_Review_Dataset_50000.csv',
                    file_path=str(default_path),
                    num_rows=df.shape[0],
                    num_columns=df.shape[1]
                )
                datasets = Dataset.objects.all().order_by('-uploaded_at')
            except Exception:
                pass

    total_predictions = PredictionHistory.objects.count()
    latest_runs = TrainingRun.objects.order_by('-trained_at')[:10]

    context = {
        'users': users,
        'datasets': datasets,
        'active_dataset': active_dataset,
        'total_predictions': total_predictions,
        'latest_runs': latest_runs,
    }
    return render(request, 'core/admin_portal.html', context)


@login_required
@require_POST
def toggle_staff(request, user_id):
    if not request.user.is_staff:
        return JsonResponse({'error': 'Unauthorized'}, status=403)
    user = get_object_or_404(User, id=user_id)
    if user == request.user:
        return JsonResponse({'error': 'Cannot toggle your own status'}, status=400)
    user.is_staff = not user.is_staff
    user.save()
    return JsonResponse({'success': True, 'is_staff': user.is_staff})


@login_required
@require_POST
def delete_user(request, user_id):
    if not request.user.is_staff:
        return JsonResponse({'error': 'Unauthorized'}, status=403)
    user = get_object_or_404(User, id=user_id)
    if user == request.user:
        return JsonResponse({'error': 'Cannot delete yourself'}, status=400)
    user.delete()
    return JsonResponse({'success': True})


@login_required
@require_POST
def create_user_action(request):
    if not request.user.is_staff:
        return JsonResponse({'error': 'Unauthorized'}, status=403)
    username = request.POST.get('username', '').strip()
    email = request.POST.get('email', '').strip()
    password = request.POST.get('password', '')
    is_staff = request.POST.get('is_staff') == 'true'

    if not username or not password:
        return JsonResponse({'error': 'Username and password required'}, status=400)
    if User.objects.filter(username=username).exists():
        return JsonResponse({'error': 'Username already exists'}, status=400)

    user = User.objects.create_user(username=username, email=email, password=password)
    user.is_staff = is_staff
    user.save()
    return JsonResponse({'success': True})


from django.conf import settings

@login_required
@require_POST
def upload_dataset_action(request):
    if not request.user.is_staff:
        messages.error(request, "Unauthorized.")
        return redirect('admin_portal')

    file = request.FILES.get('dataset_file')
    if not file:
        messages.error(request, "No file uploaded.")
        return redirect('admin_portal')

    if not file.name.endswith('.csv'):
        messages.error(request, "Invalid file format. Please upload a CSV file.")
        return redirect('admin_portal')

    try:
        import pandas as pd
        from django.core.files.storage import FileSystemStorage
        from pathlib import Path

        # Read CSV to validate
        df = pd.read_csv(file)

        # Validate required columns
        required_cols = [
            'review_text', 'rating', 'sentiment_score', 'verified_purchase',
            'helpful_votes', 'account_age_days', 'total_reviews_by_user',
            'avg_user_rating', 'review_similarity_score', 'attack_type',
            'is_fake_review', 'is_shilling_attack'
        ]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            messages.error(request, f"Missing required columns in CSV: {', '.join(missing_cols)}")
            return redirect('admin_portal')

        # Save and overwrite default model dataset
        fs = FileSystemStorage(location=settings.MEDIA_ROOT / 'datasets')
        filename = 'Shilling_Attack_Fake_Review_Dataset_50000.csv'

        dest_path = Path(settings.MEDIA_ROOT) / 'datasets' / filename
        if dest_path.exists():
            dest_path.unlink()

        fs.save(filename, file)

        # Create model entry
        Dataset.objects.create(
            name=file.name,
            file_path=str(dest_path),
            num_rows=df.shape[0],
            num_columns=df.shape[1]
        )

        messages.success(request, f"Successfully uploaded and processed dataset '{file.name}'. Total rows: {df.shape[0]}, columns: {df.shape[1]}. ML models are ready to be retrained on this new data!")
    except Exception as e:
        messages.error(request, f"Error processing dataset: {e}")

    return redirect('admin_portal')


@login_required
def become_admin_demo(request):
    user = request.user
    user.is_staff = not user.is_staff
    user.is_superuser = user.is_staff
    user.save()
    status_str = "Admin/Staff" if user.is_staff else "Regular User"
    messages.success(request, f"Your role has been toggled! You are now an {status_str}.")
    if user.is_staff:
        return redirect('admin_portal')
    return redirect('dashboard')


@login_required
def security_report_view(request):
    df = preprocessing.load_raw_dataset()
    dist = preprocessing.class_distribution(df)

    total_reviews = len(df)
    fake_count = dist['is_fake_review'].get(1, 0)
    genuine_count = dist['is_fake_review'].get(0, 0)
    shilling_count = dist['is_shilling_attack'].get(1, 0)
    normal_count = dist['is_shilling_attack'].get(0, 0)

    fake_pct = (fake_count / total_reviews) * 100 if total_reviews else 0
    shilling_pct = (shilling_count / total_reviews) * 100 if total_reviews else 0

    # Attack type breakdown
    attack_types = dist['attack_type']
    attack_breakdown = []
    for name, val in attack_types.items():
        if name != 'Genuine':
            pct = (val / total_reviews) * 100 if total_reviews else 0
            attack_breakdown.append({
                'name': name + ' Attack' if not name.lower().endswith('attack') else name,
                'count': val,
                'pct': pct,
                'threat_level': 'High' if pct > 5 else 'Medium'
            })

    # Vulnerability by category
    cat_threat = []
    if 'category' in df.columns:
        for cat in df['category'].unique():
            cat_df = df[df['category'] == cat]
            cat_total = len(cat_df)
            cat_fake = cat_df['is_fake_review'].sum()
            cat_shill = cat_df['is_shilling_attack'].sum()
            fake_p = (cat_fake / cat_total) * 100 if cat_total else 0
            shill_p = (cat_shill / cat_total) * 100 if cat_total else 0
            cat_threat.append({
                'category': cat,
                'total': cat_total,
                'fake_pct': fake_p,
                'shill_pct': shill_p,
                'risk_score': (fake_p + shill_p) / 2
            })
        cat_threat = sorted(cat_threat, key=lambda x: x['risk_score'], reverse=True)

    # Latest model metrics
    best_models = {}
    for target, label in TARGET_LABELS.items():
        latest_run = TrainingRun.objects.filter(target=target).order_by('-trained_at').first()
        if latest_run:
            metrics = latest_run.metrics.all()
            best_m = metrics.filter(is_best=True).first()
            if best_m:
                best_models[target] = {
                    'label': label,
                    'model_name': best_m.model_name,
                    'accuracy': best_m.accuracy * 100,
                    'precision': best_m.precision * 100,
                    'recall': best_m.recall * 100,
                    'f1_score': best_m.f1_score * 100,
                }

    context = {
        'total_reviews': total_reviews,
        'fake_count': fake_count,
        'genuine_count': genuine_count,
        'shilling_count': shilling_count,
        'normal_count': normal_count,
        'fake_pct': fake_pct,
        'shilling_pct': shilling_pct,
        'attack_breakdown': attack_breakdown,
        'cat_threat': cat_threat[:5],  # Top 5 targeted categories
        'best_models': best_models,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
    }
    return render(request, 'core/security_report.html', context)
