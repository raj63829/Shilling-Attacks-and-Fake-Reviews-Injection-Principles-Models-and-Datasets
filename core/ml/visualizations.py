"""
Server-side chart generation (Matplotlib/Seaborn -> base64 PNG) for embedding
directly in templates without needing extra static files or media storage.
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

plt.rcParams['figure.facecolor'] = '#1a1d29'
plt.rcParams['axes.facecolor'] = '#1a1d29'
plt.rcParams['savefig.facecolor'] = '#1a1d29'
plt.rcParams['text.color'] = '#e4e6eb'
plt.rcParams['axes.labelcolor'] = '#e4e6eb'
plt.rcParams['xtick.color'] = '#b0b3b8'
plt.rcParams['ytick.color'] = '#b0b3b8'
plt.rcParams['axes.edgecolor'] = '#3a3d4a'


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def confusion_matrix_png(cm, label_names) -> str:
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='rocket_r', cbar=True,
        xticklabels=label_names, yticklabels=label_names, ax=ax,
        linewidths=0.5, linecolor='#2a2d3a'
    )
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix', color='#e4e6eb', fontsize=12)
    plt.xticks(rotation=35, ha='right')
    plt.yticks(rotation=0)
    fig.tight_layout()
    return _fig_to_base64(fig)


def model_comparison_bar_png(results: dict) -> str:
    """results: {model_name: {accuracy, precision, recall, f1_score, ...}}"""
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    colors = ['#6c5ce7', '#00cec9', '#fd79a8', '#fdcb6e']

    x = np.arange(len(models))
    width = 0.2
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for i, metric in enumerate(metrics):
        values = [results[m][metric] for m in models]
        ax.bar(x + i * width, values, width, label=metric.capitalize(), color=colors[i])

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison', color='#e4e6eb', fontsize=12)
    ax.legend(loc='lower right', fontsize=8, facecolor='#1a1d29', edgecolor='#3a3d4a', labelcolor='#e4e6eb')
    fig.tight_layout()
    return _fig_to_base64(fig)


def model_comparison_line_png(results: dict) -> str:
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    colors = ['#6c5ce7', '#00cec9', '#fd79a8', '#fdcb6e']

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, metric in enumerate(metrics):
        values = [results[m][metric] for m in models]
        ax.plot(models, values, marker='o', label=metric.capitalize(), color=colors[i], linewidth=2)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Trend', color='#e4e6eb', fontsize=12)
    ax.legend(loc='lower right', fontsize=8, facecolor='#1a1d29', edgecolor='#3a3d4a', labelcolor='#e4e6eb')
    ax.grid(alpha=0.15)
    fig.tight_layout()
    return _fig_to_base64(fig)


def pie_chart_png(data: dict, title: str) -> str:
    labels = list(data.keys())
    values = list(data.values())
    palette = sns.color_palette('mako', len(labels))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, autopct='%1.1f%%', colors=palette,
        textprops={'color': '#e4e6eb', 'fontsize': 9},
        wedgeprops={'edgecolor': '#1a1d29', 'linewidth': 1.5}
    )
    ax.set_title(title, color='#e4e6eb', fontsize=12)
    fig.tight_layout()
    return _fig_to_base64(fig)


def bar_chart_png(data: dict, title: str, xlabel: str = '', ylabel: str = 'Count') -> str:
    labels = list(data.keys())
    values = list(data.values())
    palette = sns.color_palette('rocket', len(labels))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(labels, values, color=palette)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color='#e4e6eb', fontsize=12)
    plt.xticks(rotation=30, ha='right')
    fig.tight_layout()
    return _fig_to_base64(fig)


def line_chart_png(x_values, y_values, title: str, xlabel: str = '', ylabel: str = '') -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_values, y_values, marker='o', color='#6c5ce7', linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color='#e4e6eb', fontsize=12)
    ax.grid(alpha=0.15)
    plt.xticks(rotation=30, ha='right')
    fig.tight_layout()
    return _fig_to_base64(fig)


def wordcloud_png(df, is_fake: int) -> str:
    """
    Generates a word cloud image for fake (is_fake=1) or genuine (is_fake=0) reviews,
    and returns a base64 encoded PNG string.
    """
    subset = df[df['is_fake_review'] == is_fake]
    text = " ".join(subset['review_text_clean'].dropna().tolist())
    if not text.strip():
        text = "empty reviews"

    # Match system aesthetics: genuine is viridis/green, fake is flare/reddish
    colormap = 'viridis' if is_fake == 0 else 'flare'

    wc = WordCloud(
        width=500, height=350,
        background_color='#1a1d29',
        colormap=colormap,
        max_words=100,
        contour_width=1,
        contour_color='#263049'
    ).generate(text)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    fig.tight_layout(pad=0)
    return _fig_to_base64(fig)
