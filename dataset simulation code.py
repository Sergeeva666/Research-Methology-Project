import numpy as np
import pandas as pd

np.random.seed(666)

# Parameters
n_total = 400
n_per_group = 100

groups = ['Control', 'Visual_Nudge', 'Structural_Nudge', 'Both_Nudges']
group_settings = {
    'Control':          {'visual':0, 'structural':0, 'mean':0.30},
    'Visual_Nudge':     {'visual':1, 'structural':0, 'mean':0.40},
    'Structural_Nudge': {'visual':0, 'structural':1, 'mean':0.40},
    'Both_Nudges':      {'visual':1, 'structural':1, 'mean':0.50},
}

# SES distribution (evenly distributed, 33/33/34 per group)
ses_levels = ['Low', 'Medium', 'High']

def make_even_ses(n):
    # Even split into 3 categories
    n_low, n_med, n_high = n//3, n//3, n - 2*(n//3)
    return (['Low']   * n_low +
            ['Medium']* n_med +
            ['High']  * n_high)

rows = []

for group in groups:
    # Set nudge settings for this group
    visual_nudge = group_settings[group]['visual']
    structural_nudge = group_settings[group]['structural']
    mean_healthy = group_settings[group]['mean']
    
    # SES, randomized
    ses_list = make_even_ses(n_per_group)
    np.random.shuffle(ses_list)
    
    # Social endorsement: 50% in each group
    social_endorsement = [0]*50 + [1]*50
    np.random.shuffle(social_endorsement)
    
    for i in range(n_per_group):
        ses = ses_list[i]
        ses_numeric = ses_levels.index(ses)
        
        # Gender: about half/half (random)
        gender = np.random.choice(['Male','Female'])
        # Age: 18-70, normal distribution centered ~40
        age = np.clip(np.random.normal(40, 12), 18, 70)
        
        # Healthy food choice proportion
        prop_healthy = np.clip(
            np.random.normal(
                mean_healthy + 0.02*ses_numeric + 0.04*social_endorsement[i],
                0.09
            ),
            0, 1
        )

        # Attention (Likert 1-7)
        att_base = 3 + 1*visual_nudge + 1*structural_nudge + 0.4*social_endorsement[i]
        attention = np.clip(np.random.normal(att_base, 0.7), 1, 7)
        
        # Perception (Likert 1-7)
        per_base = 3.2 + 1.2*visual_nudge + 1.2*structural_nudge + 0.5*social_endorsement[i]
        perception = np.clip(np.random.normal(per_base, 0.75), 1, 7)
        
        # Social endorsement perception (Likert 1-7)
        se_perc_base = 2.0 + 3*social_endorsement[i]
        social_endorsement_perception = np.clip(np.random.normal(se_perc_base, 1), 1, 7)
        
        # Store row
        rows.append({
            'group': group,
            'visual_nudge': visual_nudge,
            'structural_nudge': structural_nudge,
            'social_endorsement': social_endorsement[i],
            'SES': ses,
            'gender': gender,
            'age': round(age),
            'prop_healthy': prop_healthy,
            'attention': attention,
            'perception': perception,
            'social_endorsement_perception': social_endorsement_perception
        })

df = pd.DataFrame(rows)
df.to_csv('simulated_nudge_study.csv', index=False)

