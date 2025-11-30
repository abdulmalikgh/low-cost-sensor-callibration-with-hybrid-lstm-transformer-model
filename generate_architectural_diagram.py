import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Set Times New Roman font to match your thesis
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

fig, ax = plt.subplots(1, 1, figsize=(12, 10))
ax.set_xlim(0, 10)
ax.set_ylim(-0.5, 13)
ax.axis('off')

# Color scheme
color_input = '#E8F4F8'
color_transformer = '#B3D9FF'
color_lstm = '#C8E6C9'
color_dense = '#FFE0B2'
color_output = '#FFCDD2'

def draw_box(ax, x, y, width, height, text, color, fontsize=9):
    """Draw a rounded rectangle box with text"""
    box = FancyBboxPatch((x, y), width, height, 
                         boxstyle="round,pad=0.1", 
                         edgecolor='black', 
                         facecolor=color, 
                         linewidth=1.5)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text, 
           ha='center', va='center', fontsize=fontsize, weight='bold')

def draw_arrow(ax, x1, y1, x2, y2, style='->', lw=2):
    """Draw an arrow between two points"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle=style, 
                           mutation_scale=20, 
                           linewidth=lw,
                           color='black')
    ax.add_patch(arrow)

def draw_dimension(ax, x, y, text, fontsize=8):
    """Draw dimension text"""
    ax.text(x, y, text, ha='center', va='center', 
           fontsize=fontsize, style='italic', color='#424242')

# INPUT LAYER
draw_box(ax, 3.5, 11.8, 3, 0.8, 'Input Sequence\n(24, 3)', color_input)
draw_dimension(ax, 5, 11.2, '24 hours × [PM2.5, RH, Temp]', fontsize=9)

# Arrow down from input
draw_arrow(ax, 5, 11.8, 5, 10.9)

# SPLIT POINT
split_y = 10.8
ax.plot([5, 5], [10.9, split_y], 'k-', linewidth=2)
ax.plot([5, 2], [split_y, split_y], 'k-', linewidth=2)
ax.plot([5, 8], [split_y, split_y], 'k-', linewidth=2)

# ============ TRANSFORMER BRANCH (LEFT) ============
# Dense + Positional Encoding
draw_box(ax, 0.5, 9.8, 3, 0.7, 'Dense(32) +\nPositional Encoding', color_transformer, fontsize=8)
draw_arrow(ax, 2, split_y, 2, 10.5)
draw_dimension(ax, 3.8, 10.2, '(24, 32)', fontsize=7)

# Transformer Layer 1
draw_box(ax, 0.5, 8.6, 3, 0.9, 'Transformer Layer 1\nMulti-Head Attention (4 heads)', color_transformer, fontsize=8)
draw_arrow(ax, 2, 9.8, 2, 9.5)
draw_dimension(ax, 3.8, 9.0, '(24, 32)', fontsize=7)

# Layer Norm + FFN
draw_box(ax, 0.5, 7.6, 3, 0.7, 'LayerNorm + FFN +\nLayerNorm', color_transformer, fontsize=8)
draw_arrow(ax, 2, 8.6, 2, 8.3)

# Transformer Layer 2
draw_box(ax, 0.5, 6.4, 3, 0.9, 'Transformer Layer 2\nMulti-Head Attention (4 heads)', color_transformer, fontsize=8)
draw_arrow(ax, 2, 7.6, 2, 7.3)
draw_dimension(ax, 3.8, 6.8, '(24, 32)', fontsize=7)

# Layer Norm + FFN
draw_box(ax, 0.5, 5.4, 3, 0.7, 'LayerNorm + FFN +\nLayerNorm', color_transformer, fontsize=8)
draw_arrow(ax, 2, 6.4, 2, 6.1)

# Extract Last Time Step
draw_box(ax, 0.5, 4.3, 3, 0.7, 'Extract Last\nTime Step', color_transformer, fontsize=8)
draw_arrow(ax, 2, 5.4, 2, 5.0)
draw_dimension(ax, 3.8, 4.65, '(32,)', fontsize=7)

# ============ BIDIRECTIONAL LSTM BRANCH (RIGHT) ============
# Bidirectional LSTM
draw_box(ax, 6.5, 8.8, 3, 1.2, 'Bidirectional LSTM(64)\nForward (64) + Backward (64)', color_lstm, fontsize=8)
draw_arrow(ax, 8, split_y, 8, 10.0)
draw_dimension(ax, 9.8, 9.3, '(128,)', fontsize=7)

# Arrow showing bidirectionality
ax.annotate('', xy=(7.2, 9.8), xytext=(7.2, 9.0),
            arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5))
ax.annotate('', xy=(8.8, 9.0), xytext=(8.8, 9.8),
            arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5))
ax.text(6.3, 9.4, 'Forward', fontsize=7, color='darkgreen', rotation=90, va='center')
ax.text(9.1, 9.4, 'Backward', fontsize=7, color='darkgreen', rotation=90, va='center')

# ============ CONCATENATION POINT ============
concat_y = 3.3
draw_arrow(ax, 2, 4.3, 2, concat_y + 0.5)
draw_arrow(ax, 8, 8.8, 8, 3.8)

# Merge arrows
ax.plot([2, 5], [3.8, 3.8], 'k-', linewidth=2)
ax.plot([8, 5], [3.8, 3.8], 'k-', linewidth=2)
draw_arrow(ax, 5, 3.8, 5, 3.5)

draw_box(ax, 3.5, 2.5, 3, 0.7, 'Concatenate', color_dense, fontsize=9)
draw_dimension(ax, 5, 2.1, '(160,) = [32 + 128]', fontsize=7)

# ============ FINAL LAYERS ============
# Dense layer
draw_box(ax, 3.5, 1.4, 3, 0.7, 'Dense(32, ReLU)', color_dense, fontsize=9)
draw_arrow(ax, 5, 2.5, 5, 2.1)
draw_dimension(ax, 6.8, 1.75, '(32,)', fontsize=7)

# Dropout
draw_box(ax, 3.5, 0.3, 3, 0.7, 'Dropout(0.1)', color_dense, fontsize=9)
draw_arrow(ax, 5, 1.4, 5, 1.0)

# Output layer
draw_box(ax, 3.5, -0.4, 3, 0.7, 'Dense(1)\nPredicted PM2.5', color_output, fontsize=9)
draw_arrow(ax, 5, 0.3, 5, -0.1)
draw_dimension(ax, 6.5, -0.05, '(1,)', fontsize=7)

# ============ LABELS AND ANNOTATIONS ============
# Branch labels
ax.text(2, 11.1, 'Transformer Branch', fontsize=11, weight='bold',
       ha='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black', linewidth=1.5))
ax.text(8, 11.1, 'LSTM Branch', fontsize=11, weight='bold',
       ha='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black', linewidth=1.5))

# Legend
legend_elements = [
    mpatches.Patch(color=color_input, label='Input', edgecolor='black'),
    mpatches.Patch(color=color_transformer, label='Transformer Components', edgecolor='black'),
    mpatches.Patch(color=color_lstm, label='LSTM Components', edgecolor='black'),
    mpatches.Patch(color=color_dense, label='Dense Layers', edgecolor='black'),
    mpatches.Patch(color=color_output, label='Output', edgecolor='black')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9,
         framealpha=0.9, bbox_to_anchor=(1.0, -0.05), prop={'family': 'Times New Roman'})

plt.tight_layout()
plt.savefig('lstm_transformer_hybrid_architecture.png', dpi=300, bbox_inches='tight')
print("Architecture diagram saved as 'lstm_transformer_hybrid_architecture.png'")
plt.close()