"""
某AIGC平台 - 用户付费倾向预测模型
User Payment Propensity Prediction Model

背景：基于用户行为数据预测其未来7天内付费概率，
     支撑积分充值推荐的差异化触达策略。

数据说明：本脚本使用模拟数据（对标某AIGC平台用户行为特征），
         所有数值已脱敏处理，特征设计与PRD V2.0一致。

Author: AIGC商业化实践
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    roc_curve, precision_recall_curve
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 数据生成（模拟某AIGC平台用户行为数据）
# ============================================================

np.random.seed(42)
N = 50000  # 模拟用户量（示例值）

def generate_aigc_user_data(n_users):
    """
    生成模拟AIGC平台用户数据
    特征设计对应PRD V2.0 第五章特征工程
    """
    # 用户付费状态分布（免费60% / 在期会员30% / 会员过期10%）
    membership_status = np.random.choice(
        ['free', 'active_member', 'expired_member'],
        size=n_users, p=[0.60, 0.30, 0.10]
    )

    # ---- 基础行为特征 ----
    # 近7/14/30天登录次数
    login_7d  = np.random.poisson(lam=3, size=n_users).clip(0, 30)
    login_14d = login_7d + np.random.poisson(lam=3, size=n_users).clip(0, 30)
    login_30d = login_14d + np.random.poisson(lam=5, size=n_users).clip(0, 60)

    # 日均积分消耗量（会员消耗更多）
    base_consumption = np.where(
        membership_status == 'active_member', 30,
        np.where(membership_status == 'free', 20, 10)
    )
    daily_consumption = (
        base_consumption * np.random.lognormal(0, 0.5, n_users)
    ).clip(0, 200)

    # 积分消耗趋势（近7天 vs 近30天，正值=加速消耗）
    consumption_trend = np.random.normal(0, 0.3, n_users)

    # 当前积分余额（低余额用户更可能付费）
    credit_balance = np.random.exponential(scale=50, size=n_users).clip(0, 500)
    # 低余额区间用户特殊处理（具体阈值已脱敏）
    low_balance_mask = credit_balance < 8
    credit_balance[low_balance_mask] = np.random.uniform(0, 8, low_balance_mask.sum())

    # ---- 付费历史特征 ----
    has_paid_history = np.random.binomial(1, p=0.35, size=n_users)
    payment_count = np.where(has_paid_history, np.random.poisson(2, n_users), 0)
    days_since_last_payment = np.where(
        has_paid_history,
        np.random.exponential(scale=30, size=n_users).clip(1, 365),
        999  # 从未付费用户用999标记
    )
    avg_payment_amount = np.where(
        has_paid_history,
        np.random.lognormal(3, 1, n_users).clip(9.9, 1399),
        0
    )

    # ---- 会员状态特征 ----
    days_to_expire = np.where(
        membership_status == 'active_member',
        np.random.randint(1, 365, n_users),
        0
    )

    # ---- AIGC业务专属特征（PRD V2.0新增）----
    # 是否生成过超1分钟长视频（高价值行为）
    has_long_video = np.random.binomial(1, p=0.15, size=n_users)

    # 是否使用过高级功能（ControlNet/数字人/风格参考）
    has_advanced_feature = np.random.binomial(1, p=0.20, size=n_users)

    # 是否有作品下载/分享行为
    has_download_share = np.random.binomial(1, p=0.30, size=n_users)

    # 功能使用多样性（使用功能种类数，1-5）
    feature_diversity = np.random.randint(1, 6, n_users)

    # 付费后积分消耗速度变化（羊毛党识别：付费后消耗突降）
    consumption_drop_after_pay = np.where(
        has_paid_history,
        np.random.normal(0, 0.5, n_users),
        0
    )

    # 是否参与过限免活动（价格敏感度指标）
    participated_free_event = np.random.binomial(1, p=0.40, size=n_users)

    # 最后一次生成任务距今天数
    days_since_last_creation = np.random.exponential(scale=7, size=n_users).clip(0, 90)

    # ---- 推荐触达特征 ----
    recommendation_ctr   = np.random.beta(2, 20, n_users)  # 点击率，均值约0.09
    recommendation_close_rate = np.random.beta(3, 10, n_users)  # 关闭率

    # ============================================================
    # 标签生成（未来7天内是否付费）
    # 基于业务逻辑构建付费概率，模拟真实规律
    # ============================================================
    pay_prob = (
        0.05                                              # 基础付费率
        + 0.20 * has_paid_history                        # 有付费历史强烈正向
        - 0.003 * days_since_last_payment.clip(0, 100)  # 距上次付费越久越不付
        + 0.15 * (membership_status == 'expired_member') # 会员过期付费意愿强
        - 0.05 * (membership_status == 'free')           # 免费用户付费意愿弱
        + 0.10 * (credit_balance < 8).astype(float)     # 低余额触发付费需求
        + 0.08 * consumption_trend.clip(0, 1)           # 消耗加速正向
        + 0.06 * has_long_video                          # 高价值行为用户
        + 0.05 * has_advanced_feature                    # 专业用户
        + 0.03 * (days_to_expire < 7).astype(float)     # 临期会员
        - 0.04 * consumption_drop_after_pay.clip(-1, 0) # 羊毛党负向
        + np.random.normal(0, 0.05, n_users)             # 随机噪声
    ).clip(0, 1)

    paid_label = np.random.binomial(1, p=pay_prob)

    df = pd.DataFrame({
        # 基础行为
        'login_7d':                  login_7d,
        'login_14d':                 login_14d,
        'login_30d':                 login_30d,
        'daily_consumption':         daily_consumption,
        'consumption_trend':         consumption_trend,
        'credit_balance':            credit_balance,
        # 付费历史
        'has_paid_history':          has_paid_history,
        'payment_count':             payment_count,
        'days_since_last_payment':   days_since_last_payment,
        'avg_payment_amount':        avg_payment_amount,
        # 会员状态
        'membership_status':         membership_status,
        'days_to_expire':            days_to_expire,
        # AIGC专属
        'has_long_video':            has_long_video,
        'has_advanced_feature':      has_advanced_feature,
        'has_download_share':        has_download_share,
        'feature_diversity':         feature_diversity,
        'consumption_drop_after_pay':consumption_drop_after_pay,
        'participated_free_event':   participated_free_event,
        'days_since_last_creation':  days_since_last_creation,
        # 推荐触达
        'recommendation_ctr':        recommendation_ctr,
        'recommendation_close_rate': recommendation_close_rate,
        # 标签
        'paid_label':                paid_label,
    })
    return df

print("=" * 60)
print("某AIGC平台 - 用户付费倾向预测模型")
print("=" * 60)
print("\n[1/6] 生成模拟数据...")
df = generate_aigc_user_data(N)

# 正负样本比
pos_rate = df['paid_label'].mean()
print(f"    样本量: {len(df):,}")
print(f"    付费用户占比: {pos_rate:.1%}（正负比约 1:{int(1/pos_rate)-1}）")


# ============================================================
# 2. 特征工程
# ============================================================
print("\n[2/6] 特征工程...")

# 会员状态编码
le = LabelEncoder()
df['membership_status_enc'] = le.fit_transform(df['membership_status'])

# 衍生特征
df['low_balance_flag']    = (df['credit_balance'] < 8).astype(int)     # 低余额预警
df['near_expire_flag']    = (df['days_to_expire'] < 7).astype(int)     # 临期预警
df['login_acceleration']  = df['login_7d'] / (df['login_30d'] / 4 + 1) # 近期登录加速度
df['payment_frequency']   = df['payment_count'] / (df['days_since_last_payment'].clip(1, 999) / 30 + 1)
df['churner_risk_flag']   = (                                            # 羊毛党风险
    (df['consumption_drop_after_pay'] < -0.3) &
    (df['participated_free_event'] == 1)
).astype(int)

FEATURES = [
    # 基础行为
    'login_7d', 'login_14d', 'login_30d',
    'daily_consumption', 'consumption_trend', 'credit_balance',
    # 付费历史
    'has_paid_history', 'payment_count',
    'days_since_last_payment', 'avg_payment_amount',
    # 会员状态
    'membership_status_enc', 'days_to_expire',
    # AIGC专属
    'has_long_video', 'has_advanced_feature', 'has_download_share',
    'feature_diversity', 'consumption_drop_after_pay',
    'participated_free_event', 'days_since_last_creation',
    # 推荐触达
    'recommendation_ctr', 'recommendation_close_rate',
    # 衍生特征
    'low_balance_flag', 'near_expire_flag',
    'login_acceleration', 'payment_frequency', 'churner_risk_flag',
]

X = df[FEATURES]
y = df['paid_label']
print(f"    特征数量: {len(FEATURES)}")
print(f"    其中AIGC专属特征: 7个")
print(f"    衍生特征: 5个")


# ============================================================
# 3. 时间序列切割（防数据泄露）
# ============================================================
print("\n[3/6] 时间序列切割（防数据泄露）...")

# 模拟时间序列：按用户ID排序模拟时间顺序
# 真实场景：按observation_date切割，训练集用T-30至T-8，验证集T-7至T-1，测试集T
train_size = int(0.70 * len(df))
val_size   = int(0.15 * len(df))

X_train = X.iloc[:train_size]
y_train = y.iloc[:train_size]
X_val   = X.iloc[train_size:train_size+val_size]
y_val   = y.iloc[train_size:train_size+val_size]
X_test  = X.iloc[train_size+val_size:]
y_test  = y.iloc[train_size+val_size:]

print(f"    训练集: {len(X_train):,} 样本")
print(f"    验证集: {len(X_val):,} 样本")
print(f"    测试集: {len(X_test):,} 样本")
print(f"    注：按时间顺序切割，禁止随机打散，防止数据泄露")


# ============================================================
# 4. LightGBM模型训练
# ============================================================
print("\n[4/6] LightGBM模型训练...")

# 样本不平衡处理：调整正样本权重
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"    正负样本比: 1:{scale_pos_weight:.1f}，启用scale_pos_weight")

params = {
    'objective':        'binary',
    'metric':           ['auc', 'average_precision'],
    'learning_rate':    0.05,
    'num_leaves':       63,
    'max_depth':        -1,
    'min_child_samples':50,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq':     5,
    'scale_pos_weight': scale_pos_weight,   # 样本不平衡处理
    'reg_alpha':        0.1,
    'reg_lambda':       0.1,
    'verbose':          -1,
    'random_state':     42,
}

train_data = lgb.Dataset(X_train, label=y_train)
val_data   = lgb.Dataset(X_val,   label=y_val, reference=train_data)

callbacks = [
    lgb.early_stopping(stopping_rounds=50, verbose=False),
    lgb.log_evaluation(period=-1)
]

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[train_data, val_data],
    valid_names=['train', 'val'],
    callbacks=callbacks
)

print(f"    最优迭代轮次: {model.best_iteration}")


# ============================================================
# 5. 模型评估
# ============================================================
print("\n[5/6] 模型评估...")

y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
y_pred_label = (y_pred_proba >= 0.5).astype(int)

auc_roc = roc_auc_score(y_test, y_pred_proba)
auc_pr  = average_precision_score(y_test, y_pred_proba)

print(f"\n    ┌─────────────────────────────┐")
print(f"    │  AUC-ROC : {auc_roc:.4f}           │")
print(f"    │  AUC-PR  : {auc_pr:.4f}           │")
print(f"    │  目标值  : AUC-ROC>0.75    │")
print(f"    │  达标状态: {'✓ 达标' if auc_roc > 0.75 else '✗ 未达标'}              │")
print(f"    └─────────────────────────────┘")

# 用户三档分层评估
df_test = X_test.copy()
df_test['pay_score'] = y_pred_proba
df_test['actual_label'] = y_test.values
df_test['score_level'] = pd.cut(
    y_pred_proba,
    bins=[-0.001, 0.3, 0.6, 1.001],
    labels=['low', 'mid', 'high']
)

print("\n    用户分层评估（三档）：")
print(f"    {'层级':<8}{'用户占比':<12}{'实际付费率':<12}{'提升倍数':<10}")
print(f"    {'-'*42}")
overall_rate = df_test['actual_label'].mean()
for level in ['high', 'mid', 'low']:
    mask = df_test['score_level'] == level
    count = mask.sum()
    rate  = df_test.loc[mask, 'actual_label'].mean()
    lift  = rate / overall_rate if overall_rate > 0 else 0
    print(f"    {level:<8}{count/len(df_test):.1%}{'':>4}{rate:.1%}{'':>6}{lift:.2f}x")

print(f"\n    整体付费率: {overall_rate:.1%}")
print(f"\n    高意愿层 Precision/Recall：")
high_mask  = df_test['score_level'] == 'high'
precision  = df_test.loc[high_mask, 'actual_label'].mean()
recall     = df_test.loc[high_mask, 'actual_label'].sum() / df_test['actual_label'].sum()
print(f"    Precision@高意愿层: {precision:.1%}（目标>60%）{'✓' if precision > 0.6 else '✗'}")
print(f"    Recall@高意愿层:    {recall:.1%}（目标>40%）{'✓' if recall > 0.4 else '✗'}")


# ============================================================
# 6. 可视化输出
# ============================================================
print("\n[6/6] 生成可视化报告...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('某AIGC平台 - Payment Propensity Model\nEvaluation Report',
             fontsize=14, fontweight='bold', y=0.98)

# 图1：ROC曲线
ax1 = axes[0, 0]
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
ax1.plot(fpr, tpr, color='#2E75B6', lw=2, label=f'ROC (AUC = {auc_roc:.3f})')
ax1.plot([0,1],[0,1], 'k--', lw=1, alpha=0.5)
ax1.axvline(x=0.2, color='gray', linestyle=':', alpha=0.5)
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.set_title('ROC Curve')
ax1.legend(loc='lower right')
ax1.set_xlim([0, 1])
ax1.set_ylim([0, 1.02])
ax1.grid(True, alpha=0.3)

# 图2：PR曲线
ax2 = axes[0, 1]
precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
ax2.plot(recall_curve, precision_curve, color='#E74C3C', lw=2,
         label=f'PR (AUC-PR = {auc_pr:.3f})')
ax2.axhline(y=overall_rate, color='gray', linestyle='--', alpha=0.5,
            label=f'Baseline = {overall_rate:.3f}')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.set_title('Precision-Recall Curve\n(Key metric for imbalanced data)')
ax2.legend()
ax2.set_xlim([0, 1])
ax2.set_ylim([0, 1.02])
ax2.grid(True, alpha=0.3)

# 图3：特征重要性（Top 15）
ax3 = axes[1, 0]
importance_df = pd.DataFrame({
    'feature': FEATURES,
    'importance': model.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=True).tail(15)

colors = ['#E74C3C' if any(k in f for k in
          ['long_video', 'advanced', 'download', 'diversity',
           'drop_after', 'free_event', 'creation'])
          else '#2E75B6' for f in importance_df['feature']]

ax3.barh(importance_df['feature'], importance_df['importance'],
         color=colors, alpha=0.85)
ax3.set_xlabel('Feature Importance (Gain)')
ax3.set_title('Top 15 Feature Importance\n(Red = AIGC-specific features)')
ax3.grid(True, alpha=0.3, axis='x')

# 图4：用户分层付费率分布
ax4 = axes[1, 1]
level_stats = df_test.groupby('score_level', observed=True)['actual_label'].agg(
    ['mean', 'count']).reindex(['high', 'mid', 'low'])
bars = ax4.bar(
    ['High\n(score>=0.6)', 'Mid\n(0.3-0.6)', 'Low\n(score<0.3)'],
    level_stats['mean'],
    color=['#2E75B6', '#F39C12', '#95A5A6'],
    alpha=0.85, width=0.5
)
ax4.axhline(y=overall_rate, color='red', linestyle='--', alpha=0.7,
            label=f'Overall avg: {overall_rate:.1%}')
for bar, (_, row) in zip(bars, level_stats.iterrows()):
    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
             f'{row["mean"]:.1%}\n(n={int(row["count"]):,})',
             ha='center', va='bottom', fontsize=9, fontweight='bold')
ax4.set_ylabel('Actual Payment Rate')
ax4.set_title('Payment Rate by Score Level\n(User Segmentation Validation)')
ax4.legend()
ax4.set_ylim([0, min(1.0, level_stats['mean'].max() * 1.3)])
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/model_evaluation_report.png',
            dpi=150, bbox_inches='tight')
print("    可视化报告已保存")

# PSI监控示例
print("\n" + "=" * 60)
print("特征稳定性监控（PSI示例）")
print("=" * 60)

def calculate_psi(expected, actual, buckets=10):
    def get_bins(data, n):
        quantiles = np.linspace(0, 100, n+1)
        bins = np.percentile(data, quantiles)
        bins = np.unique(bins)
        return bins
    bins = get_bins(expected, buckets)
    exp_pct = np.histogram(expected, bins=bins)[0] / len(expected)
    act_pct = np.histogram(actual,   bins=bins)[0] / len(actual)
    exp_pct = np.where(exp_pct == 0, 0.0001, exp_pct)
    act_pct = np.where(act_pct == 0, 0.0001, act_pct)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return psi

# 模拟线上数据（加入轻微漂移）
for feat in ['daily_consumption', 'credit_balance', 'days_since_last_payment']:
    train_vals = X_train[feat].values
    test_vals  = X_test[feat].values * np.random.uniform(0.95, 1.05)
    psi_val    = calculate_psi(train_vals, test_vals)
    status = "稳定" if psi_val < 0.1 else ("轻微漂移" if psi_val < 0.2 else "严重漂移")
    print(f"  {feat:<35} PSI={psi_val:.4f}  [{status}]")

print("\n" + "=" * 60)
print("模型评估完成")
print("=" * 60)
print(f"""
核心指标汇总：
  AUC-ROC:              {auc_roc:.4f}  {'✓ 达标(>0.75)' if auc_roc>0.75 else '✗ 未达标'}
  AUC-PR:               {auc_pr:.4f}  {'✓ 达标(>0.40)' if auc_pr>0.4 else '✗ 未达标'}
  Precision@高意愿层:   {precision:.1%}  {'✓ 达标(>60%)' if precision>0.6 else '✗ 未达标'}
  Recall@高意愿层:      {recall:.1%}  {'✓ 达标(>40%)' if recall>0.4 else '✗ 未达标'}

输出文件：
  model_evaluation_report.png  - 四象限评估报告
""")


# ============================================================
# 补充：阈值敏感性分析
# 面试准备：不同阈值下 Precision / Recall / 覆盖率对比
# ============================================================

print("\n" + "=" * 60)
print("阈值敏感性分析（面试备用数据）")
print("=" * 60)

thresholds = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]

print(f"\n{'阈值':<8}{'高意愿用户占比':<16}{'Precision':<12}{'Recall':<10}{'F1':<8}{'业务解读'}")
print("-" * 80)

results = []
for thresh in thresholds:
    pred = (y_pred_proba >= thresh).astype(int)
    tp = ((pred == 1) & (y_test.values == 1)).sum()
    fp = ((pred == 1) & (y_test.values == 0)).sum()
    fn = ((pred == 0) & (y_test.values == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    coverage  = pred.mean()

    if thresh <= 0.40:
        note = "覆盖过广，大量误触达"
    elif thresh <= 0.55:
        note = "覆盖较广，打扰率偏高"
    elif thresh == 0.60:
        note = "★ 当前默认，高Recall优先"
    elif thresh == 0.75:
        note = "★ 推荐备选，Precision/Recall均衡"
    elif thresh >= 0.80:
        note = "精准但覆盖不足"
    else:
        note = "过渡区间"

    results.append({
        'threshold': thresh, 'coverage': coverage,
        'precision': precision, 'recall': recall, 'f1': f1, 'note': note
    })
    print(f"{thresh:<8.2f}{coverage:<16.1%}{precision:<12.1%}{recall:<10.1%}{f1:<8.3f}{note}")

print("\n面试核心数据点：")
print(f"  阈值 0.60：Precision {results[5]['precision']:.1%}  Recall {results[5]['recall']:.1%}  覆盖 {results[5]['coverage']:.1%} → 高Recall，适合不想错过付费用户")
print(f"  阈值 0.75：Precision {results[7]['precision']:.1%}  Recall {results[7]['recall']:.1%}  覆盖 {results[7]['coverage']:.1%} → 均衡，适合控制打扰率")
print(f"\n业务决策建议：")
print(f"  若KPI是充值GMV最大化  → 选 0.60（覆盖更多潜在付费用户）")
print(f"  若KPI是用户体验/打扰率 → 选 0.75（减少无效推荐）")
print(f"  最终阈值应由AB实验数据决定，而非离线指标拍板")

# 可视化：阈值 vs Precision/Recall曲线
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']

fig, ax = plt.subplots(figsize=(10, 5))
thresh_list  = [r['threshold'] for r in results]
prec_list    = [r['precision'] for r in results]
rec_list     = [r['recall']    for r in results]
cover_list   = [r['coverage']  for r in results]

ax.plot(thresh_list, prec_list,  'o-', color='#2E75B6', lw=2, label='Precision')
ax.plot(thresh_list, rec_list,   's-', color='#E74C3C', lw=2, label='Recall')
ax.plot(thresh_list, cover_list, '^--', color='#95A5A6', lw=1.5, label='High-intent Coverage')

ax.axvline(x=0.60, color='#2E75B6', linestyle=':', alpha=0.7, label='Default (0.60)')
ax.axvline(x=0.75, color='#E74C3C', linestyle=':', alpha=0.7, label='Alternative (0.75)')

ax.annotate(f"P={results[5]['precision']:.0%}\nR={results[5]['recall']:.0%}",
            xy=(0.60, results[5]['precision']), xytext=(0.62, results[5]['precision']+0.05),
            fontsize=9, color='#2E75B6',
            arrowprops=dict(arrowstyle='->', color='#2E75B6', lw=1))

ax.annotate(f"P={results[7]['precision']:.0%}\nR={results[7]['recall']:.0%}",
            xy=(0.75, results[7]['precision']), xytext=(0.77, results[7]['precision']-0.08),
            fontsize=9, color='#E74C3C',
            arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1))

ax.set_xlabel('Threshold', fontsize=11)
ax.set_ylabel('Rate', fontsize=11)
ax.set_title('Threshold Sensitivity Analysis\nPrecision / Recall / Coverage Trade-off', fontsize=12)
ax.legend(loc='center right', fontsize=9)
ax.set_xlim([0.25, 0.90])
ax.set_ylim([0, 1.05])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('threshold_sensitivity.png', dpi=150, bbox_inches='tight')
print("\n阈值敏感性分析图已保存：threshold_sensitivity.png")
