# np = 数字の計算を超高速にする道具
# 普通のPythonより100倍速く計算できる
import pandas as pd
# pd = 表を扱う道具（Excelみたいな）
# CSVを読んだり、列を消したりする
import matplotlib.pyplot as plt
# plt = グラフを描く道具
# 棒グラフ、折れ線グラフなど
import seaborn as sns
# sns = もっとキレイなグラフを描く道具
# matplotlibの上位互換。見た目がおしゃれ
#seaborn = matplotlibの上に乗っかって動いてる。seaborn だけ import しても裏側では matplotlib が動いてる。

#思いつく限り
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib
#from google.colab import files

import csv

# データセットの読み込み（1列目の User_ID をインデックスにする）
df = pd.read_csv("calories.csv", index_col=0)

df.head(3)

print(df.shape)          # (行数, 列数) が想定通りか
print(df.dtypes)         # object(文字列) が 1〜3列以内か
print(df.isnull().sum()) # すべて 0 になっているか

df.columns

"""#別にいらないかも？"""

#重複の確認には、df.duplicated() を使用します。 keep=False で重複データをすべて True ,重複していないデータ（普通のデータ）をFalse と返します。
df.duplicated(keep=False)

# True  = 重複している行
# False = 重複していない行

df.duplicated(keep=False).value_counts()

#欠損値の確認には .isnull() で確認できます。
# 欠損値の確認
df.isnull()[:5] # [:5] で表示する行を指定

#Trueの出ているところに欠損がある

# 各列の欠損数を集計
df.isnull().sum()

#0の列は欠損無し。0ではない数の列は欠損を含んでいる。

# カテゴリカル変数を含んだデータのみを抽出（カテゴリカル変数を含んだデータのみを抽出）
#文字列データを取り出したい場合は、df.select_dtypes(include='object')
  #df.select_dtypes()：指定したデータ型だけを選択して抽出する
  #Include：直訳通りの「（抽出対象として）含める・指定する」
  #object：文字データ
df_obj = df.select_dtypes(include='object')
df_obj.head(3)

#Uniqueな値を確認（データの種類数を調べる）
#各列ごとのUniqueな値を確認
#欠損値補完の方法（平均値 or 中央値）に関わらず表の中にどんなデータの種類があるのかを知ることは重要
df_uni = df_obj.nunique()
df_uni

#データ数が2つまでならLabel,3つ以上ならOne-Hot encoding、という方針を決める為の重要なStep

"""#さっきのタイトルからここまでいらないかも"""

# モデルの宣言
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

#gender列のカテゴリに何が入っているかを学習し、どの文字列にどの番号を割り当てるかを決める
le.fit(df['Gender'])

# 適用し、カテゴリを番号に変換していく
le.transform(df['Gender'])

# ==============================================================================
# 【メモ】le.transform() の役割 ➔ 【お試し調理】
# ==============================================================================
# 作ったルールに従って、実際に文字を数字に変換した「新しい数字のリスト」を<空中>に作り出します。数字のリストの結果が下記。
#カテゴリを0,1の数字に変換できました

# 変換した数字の配列を df['Gender'] に代入して上書き保存する
df['Gender'] = le.transform(df['Gender'])

# le.transform() だけだと空中に数字の配列が出るだけで df は変わらない。
# `=` で df['Gender'] に代入することで、実際の表（DataFrame）の列を 0, 1 に書き換えます。
# ※ 今回のルールでは female=0, male=1 になっています。

#上書きした内容の確認
df.head(3)

#カテゴリと数値がマッチしてるかを確認
le.classes_

# 入力変数と出力変数の切り分け
t = df['Calories'].values
x = df.drop(labels=['Calories'], axis=1).values

#Split/分割
# 2 つに分割
x_train, x_test, t_train, t_test = train_test_split(x, t, test_size=0.2, random_state=0)

#（参考）学習データのサイズ確認→8割の方
x_train.shape, t_train.shape

# （参考）テストデータのサイズ確認→2割の方
x_test.shape, t_test.shape

# 相関係数の算出
df_corr = df.corr()
df_corr.head()

#Step1:モデルの定義_線形回帰
from sklearn.linear_model import LinearRegression

model = LinearRegression()

#Step 2：モデルの学習
model.fit(x_train, t_train)

#Step3:モデルの評価
print('train score : ', model.score(x_train, t_train))
print('test score : ', model.score(x_test, t_test))

# テストデータの予測
y_pred = model.predict(x_test)

# MAEによる評価
print("MAE:", mean_absolute_error(t_test, y_pred))

# 学習後のパラメータ w(各特徴量にどれくらいの重みが割り当てられてるかということ)
# 学習後のパラメータ w（重み）と切片 b
print("w (coef_):", model.coef_)
print("b (intercept_):", model.intercept_)

#学習後のバイアス b 特徴量が全て0の時の予測値に相当する
model.intercept_

# パラメータの分布を棒グラフで可視化=重み、各情報の影響力の可視化
columns = df.columns.tolist()[:-1]
plt.figure(figsize=(10,7))
plt.bar(x=columns, height=model.coef_);

# 学習済みモデルと特徴量の列順をファイルに保存
feature_columns = df.drop(labels=['Calories'], axis=1).columns.tolist()
joblib.dump({'model': model, 'columns': feature_columns}, 'calories_model.pkl')
print("保存完了: calories_model.pkl")

