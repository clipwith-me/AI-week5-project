"""
Hospital Readmission Prediction - Workflow Diagram Visualization

This module creates a visual representation of the AI Development Workflow
using matplotlib to generate a CRISP-DM flowchart.

Author: AI Development Workflow Assignment
Date: November 2025
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines

def create_workflow_diagram():
    """
    Create a visual flowchart of the AI Development Workflow (CRISP-DM).
    """

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 18))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 24)
    ax.axis('off')

    # Color scheme
    colors = {
        'business': '#3498db',  # Blue
        'data_understanding': '#2ecc71',  # Green
        'data_prep': '#f39c12',  # Orange
        'modeling': '#e74c3c',  # Red
        'evaluation': '#9b59b6',  # Purple
        'deployment': '#1abc9c',  # Teal
        'monitoring': '#34495e'  # Dark gray
    }

    # Helper function to create box
    def create_box(x, y, width, height, text, color, fontsize=10):
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor='black',
            linewidth=2,
            alpha=0.8
        )
        ax.add_patch(box)

        # Add text
        ax.text(
            x + width/2, y + height/2,
            text,
            ha='center', va='center',
            fontsize=fontsize,
            fontweight='bold',
            color='white',
            wrap=True
        )

    # Helper function to create arrow
    def create_arrow(x1, y1, x2, y2, style='->'):
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style,
            color='black',
            linewidth=2.5,
            mutation_scale=30
        )
        ax.add_patch(arrow)

    # Helper function to create detail box
    def create_detail_box(x, y, width, height, title, items, color):
        # Box
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=1.5,
            alpha=0.3
        )
        ax.add_patch(box)

        # Title
        ax.text(
            x + width/2, y + height - 0.2,
            title,
            ha='center', va='center',
            fontsize=9,
            fontweight='bold',
            color='black'
        )

        # Items
        y_offset = y + height - 0.5
        for item in items:
            ax.text(
                x + 0.1, y_offset,
                f"• {item}",
                ha='left', va='top',
                fontsize=7,
                color='black'
            )
            y_offset -= 0.25

    # Title
    ax.text(
        5, 23,
        'AI DEVELOPMENT WORKFLOW - CRISP-DM FRAMEWORK',
        ha='center', va='center',
        fontsize=16,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=2)
    )

    # ========== STAGE 1: BUSINESS UNDERSTANDING ==========
    create_box(2.5, 20.5, 5, 1.2, 'BUSINESS UNDERSTANDING', colors['business'], fontsize=12)
    create_detail_box(
        1, 18.5, 8, 1.8,
        'Business Understanding',
        [
            'Define problem and objectives',
            'Identify stakeholders and their needs',
            'Establish success criteria (KPIs)',
            'Assess feasibility and constraints'
        ],
        colors['business']
    )

    # Arrow down
    create_arrow(5, 20.5, 5, 19.3)

    # ========== STAGE 2: DATA UNDERSTANDING ==========
    create_box(2.5, 17.8, 5, 1.2, 'DATA UNDERSTANDING', colors['data_understanding'], fontsize=12)
    create_detail_box(
        1, 15.8, 8, 1.8,
        'Data Understanding',
        [
            'Identify and collect data sources',
            'Explore data characteristics',
            'Assess data quality (completeness, accuracy)',
            'Identify potential biases'
        ],
        colors['data_understanding']
    )

    # Arrow down
    create_arrow(5, 17.8, 5, 16.6)

    # ========== STAGE 3: DATA PREPARATION ==========
    create_box(2.5, 14.8, 5, 1.2, 'DATA PREPARATION', colors['data_prep'], fontsize=12)
    create_detail_box(
        0.5, 11.5, 9, 3,
        'Data Preparation',
        [
            '1. Data Cleaning',
            '   - Handle missing values',
            '   - Detect and treat outliers',
            '   - Remove duplicates',
            '2. Feature Engineering',
            '   - Create derived features',
            '   - Encode categorical variables',
            '3. Feature Selection',
            '   - Remove low-variance features',
            '4. Data Transformation',
            '   - Normalize/standardize features',
            '5. Data Splitting (Train/Val/Test)'
        ],
        colors['data_prep']
    )

    # Arrow down
    create_arrow(5, 14.8, 5, 13.3)

    # ========== STAGE 4: MODELING ==========
    create_box(2.5, 10.5, 5, 1.2, 'MODELING', colors['modeling'], fontsize=12)
    create_detail_box(
        1, 8.5, 8, 1.8,
        'Modeling',
        [
            'Model selection (Random Forest, XGBoost, etc.)',
            'Hyperparameter tuning (Grid Search, CV)',
            'Model training on training set',
            'Feature importance analysis'
        ],
        colors['modeling']
    )

    # Arrow down
    create_arrow(5, 10.5, 5, 9.3)

    # ========== STAGE 5: EVALUATION ==========
    create_box(2.5, 7.5, 5, 1.2, 'EVALUATION', colors['evaluation'], fontsize=12)
    create_detail_box(
        0.5, 4.8, 9, 2.5,
        'Evaluation',
        [
            '1. Performance Metrics',
            '   - Confusion matrix, Precision, Recall, F1/F2',
            '2. Fairness Auditing',
            '   - Test across demographic subgroups',
            '3. Error Analysis',
            '   - Investigate false positives/negatives',
            '4. Model Validation',
            '   - Test on held-out test set'
        ],
        colors['evaluation']
    )

    # Decision arrow
    create_arrow(5, 7.5, 5, 6.3)

    # Decision box
    decision_box = patches.FancyBboxPatch(
        (3.5, 5.8), 3, 0.7,
        boxstyle="round,pad=0.05",
        facecolor='yellow',
        edgecolor='black',
        linewidth=2,
        alpha=0.8
    )
    ax.add_patch(decision_box)
    ax.text(5, 6.15, 'Model Meets\nCriteria?', ha='center', va='center', fontsize=9, fontweight='bold')

    # "No" arrow back to data prep
    create_arrow(3.5, 6.0, 1.5, 13.0, style='->')
    ax.text(2.3, 9.5, 'No\n(Iterate)', ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='black'))

    # "Yes" arrow to deployment
    create_arrow(5, 5.8, 5, 4.7)
    ax.text(5.5, 5.2, 'Yes', ha='center', va='center', fontsize=8, fontweight='bold')

    # ========== STAGE 6: DEPLOYMENT ==========
    create_box(2.5, 3.5, 5, 1.2, 'DEPLOYMENT', colors['deployment'], fontsize=12)
    create_detail_box(
        0.5, 1.2, 9, 2.1,
        'Deployment',
        [
            '1. Integration with existing systems (EHR)',
            '2. Compliance & Security (HIPAA, encryption)',
            '3. Pilot Testing (shadow mode)',
            '4. Training & Documentation for users',
            '5. Full Rollout'
        ],
        colors['deployment']
    )

    # Arrow down
    create_arrow(5, 3.5, 5, 2.3)

    # ========== STAGE 7: MONITORING ==========
    create_box(2.5, 0.2, 5, 1.0, 'MONITORING & MAINTENANCE', colors['monitoring'], fontsize=12)

    # Feedback loop arrow back to top
    create_arrow(7.5, 0.7, 9, 0.7, style='->')
    create_arrow(9, 0.7, 9, 21, style='->')
    create_arrow(9, 21, 7.5, 21, style='->')
    ax.text(9.3, 10, 'Continuous\nImprovement\nLoop', ha='left', va='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='black'),
            rotation=90)

    # Add iteration note
    ax.text(
        5, -0.5,
        'Note: The workflow is iterative. Findings in later stages often require returning to earlier stages.',
        ha='center', va='center',
        fontsize=9,
        style='italic',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', edgecolor='black', linewidth=1.5)
    )

    plt.tight_layout()
    plt.savefig('../diagrams/workflow_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✓ Workflow diagram saved: ../diagrams/workflow_diagram.png")
    plt.close()


def create_simple_workflow():
    """
    Create a simpler, more compact workflow diagram.
    """

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Define stages
    stages = [
        (5, 11, 'Business\nUnderstanding', '#3498db'),
        (5, 9.5, 'Data\nUnderstanding', '#2ecc71'),
        (5, 8, 'Data\nPreparation', '#f39c12'),
        (5, 6.5, 'Modeling', '#e74c3c'),
        (5, 5, 'Evaluation', '#9b59b6'),
        (5, 3.5, 'Deployment', '#1abc9c'),
        (5, 2, 'Monitoring', '#34495e')
    ]

    # Draw stages
    for x, y, text, color in stages:
        circle = patches.Circle(
            (x, y), 0.6,
            facecolor=color,
            edgecolor='black',
            linewidth=2,
            alpha=0.8
        )
        ax.add_patch(circle)

        ax.text(
            x, y, text,
            ha='center', va='center',
            fontsize=10,
            fontweight='bold',
            color='white'
        )

    # Draw arrows
    for i in range(len(stages) - 1):
        x1, y1 = stages[i][0], stages[i][1] - 0.6
        x2, y2 = stages[i+1][0], stages[i+1][1] + 0.6
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='->',
            color='black',
            linewidth=2,
            mutation_scale=25
        )
        ax.add_patch(arrow)

    # Feedback loop
    arrow_back = FancyArrowPatch(
        (5.6, 2), (8, 2),
        arrowstyle='->',
        color='red',
        linewidth=2,
        linestyle='dashed',
        mutation_scale=20
    )
    ax.add_patch(arrow_back)

    arrow_up = FancyArrowPatch(
        (8, 2), (8, 11),
        arrowstyle='->',
        color='red',
        linewidth=2,
        linestyle='dashed',
        mutation_scale=20
    )
    ax.add_patch(arrow_up)

    arrow_left = FancyArrowPatch(
        (8, 11), (5.6, 11),
        arrowstyle='->',
        color='red',
        linewidth=2,
        linestyle='dashed',
        mutation_scale=20
    )
    ax.add_patch(arrow_left)

    ax.text(8.5, 6.5, 'Iterative\nProcess', ha='center', va='center',
            fontsize=9, fontweight='bold', color='red', rotation=90)

    # Title
    ax.text(
        5, 0.5,
        'AI Development Workflow (CRISP-DM)',
        ha='center', va='center',
        fontsize=14,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=2)
    )

    plt.tight_layout()
    plt.savefig('../diagrams/workflow_simple.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✓ Simple workflow diagram saved: ../diagrams/workflow_simple.png")
    plt.close()


if __name__ == "__main__":
    print("=" * 70)
    print("CREATING WORKFLOW DIAGRAMS")
    print("=" * 70)

    create_workflow_diagram()
    create_simple_workflow()

    print("\n✅ Workflow diagrams created successfully!")
