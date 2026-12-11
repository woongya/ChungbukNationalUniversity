import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 시각화 설정
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# 데이터 로드
df = pd.read_csv('ai4i2020.csv')

print(f"데이터셋 형태: {df.shape}")
print(df.head())

# 결측치 및 데이터 타입 확인
df.info()

# 주요 센서 및 공정 변수
sensor_cols = [
    'Air temperature [K]', 'Process temperature [K]', 
    'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'
]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, col in enumerate(sensor_cols):
    sns.histplot(df[col], kde=True, ax=axes[i], color='steelblue')
    axes[i].set_title(f'Distribution of {col}')
    
# 남는 그래프 공간 숨기기
axes[5].set_visible(False)
plt.tight_layout()
plt.show()

# 센서 변수들 간의 피어슨 상관계수 계산
corr_matrix = df[sensor_cols].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
plt.title('Correlation Matrix of Sensor Variables')
plt.show()

# Machine failure (0: 정상, 1: 고장) 분포 확인
failure_counts = df['Machine failure'].value_counts()
failure_ratio = failure_counts / len(df) * 100

print(f"정상 데이터 비율: {failure_ratio[0]:.2f}%")
print(f"고장 데이터 비율: {failure_ratio[1]:.2f}%\n")

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Machine failure', hue='Machine failure', palette='Set2', legend=False)
plt.title('Distribution of Target Variable (Machine failure)')
plt.show()

# 세부 고장 유형 파악 (TWF, HDF, PWF, OSF, RNF)
failure_modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
print("세부 고장 유형별 발생 건수:")
print(df[failure_modes].sum())

# Compare sensor distributions between normal and failure cases.
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, col in enumerate(sensor_cols):
    sns.boxplot(
        data=df,
        x='Machine failure',
        y=col,
        hue='Machine failure',
        ax=axes[i],
        palette='Set2',
        legend=False
    )
    axes[i].set_title(f'{col} by Machine Failure')
    axes[i].set_xlabel('Machine failure')
    axes[i].set_ylabel(col)

axes[5].set_visible(False)
plt.tight_layout()
plt.show()

# Compare sensor distributions for each failure mode.
for mode in failure_modes:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, col in enumerate(sensor_cols):
        sns.boxplot(
            data=df,
            x=mode,
            y=col,
            hue=mode,
            ax=axes[i],
            palette='Set3',
            legend=False
        )
        axes[i].set_title(f'{col} by {mode}')
        axes[i].set_xlabel(mode)
        axes[i].set_ylabel(col)

    axes[5].set_visible(False)
    fig.suptitle(f'Sensor Distributions by Failure Mode: {mode}', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

# Compare failure rates across product types.
failure_rate_by_type = df.groupby('Type')['Machine failure'].mean().mul(100).reset_index()
print("\nFailure rate by product type (%):")
print(failure_rate_by_type.to_string(index=False))

plt.figure(figsize=(7, 5))
sns.barplot(
    data=failure_rate_by_type,
    x='Type',
    y='Machine failure',
    hue='Type',
    palette='viridis',
    legend=False
)
plt.title('Failure Rate by Product Type')
plt.xlabel('Product Type')
plt.ylabel('Failure Rate (%)')

for i, value in enumerate(failure_rate_by_type['Machine failure']):
    plt.text(i, value + 0.1, f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()
