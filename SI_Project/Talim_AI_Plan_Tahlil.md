# "AQLLI TA'LIM" (EDUCATION AI) — To'liq Kod va Qatorlar Tahlili

**Dataset:** [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) — 6,607 ta haqiqiy talaba, 20 ta ustun, Kaggle (CC0 litsenziya).

---

## 1-qism: Kutubxonalar va Dataset Yuklash

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

path = kagglehub.dataset_download("lainguyn123/student-performance-factors")
csv_path = os.path.join(path, 'StudentPerformanceFactors.csv')
df = pd.read_csv(csv_path)
```

### Kutubxonalar — Har biri nima uchun?

`import pandas as pd` — Ma'lumotlarni jadval (DataFrame) ko'rinishida saqlaydi. Excel kabi — qatorlar va ustunlar bilan ishlash uchun.

`import numpy as np` — Matematik massivlar va hisob-kitoblar. Statistik hisoblashlar uchun.

`import matplotlib.pyplot as plt` — Grafiklar chizish. Feature Importance diagrammasi shu orqali yasaladi.

`import seaborn as sns` — Matplotlib ustiga qurilgan chiroyli grafik kutubxonasi. Scatterplot (nuqtali grafik) chizish uchun.

`import kagglehub` — Kaggle dan dataset ni avtomatik yuklab oladi. `pip install kagglehub` kerak.

`from sklearn.ensemble import RandomForestClassifier` — 100 ta qaror daraxti qurib, umumiy ovoz bilan bashorat qiladi.

`from sklearn.model_selection import train_test_split` — Ma'lumotni 80% o'qitish va 20% test qismlariga ajratadi.

`from sklearn.metrics import accuracy_score, classification_report` — Modelning aniqligini (Accuracy, Precision, Recall) hisoblaydi.

`from sklearn.cluster import KMeans` — Talabalarni guruhlarga ajratish algoritmi.

`from sklearn.preprocessing import StandardScaler` — Raqamlarni bir xil masshtabga tushiradi (normalizatsiya).

`from sklearn.metrics.pairwise import cosine_similarity` — Ikki vektorning burchagiga qarab o'xshashlikni hisoblaydi.

`from sklearn.feature_extraction.text import CountVectorizer` — Matnli xususiyatlarni raqamli vektorga aylantiradi.

`kagglehub.dataset_download(...)` — Kaggle dan "Student Performance Factors" CSV faylini kompyuterga yuklab oladi. Internetga ulangan bo'lishi shart.

`pd.read_csv(csv_path)` — CSV faylni Pandas DataFrame ga o'qiydi. 6,607 qator, 20 ustunli jadval hosil bo'ladi.

---

## 2-qism: Ma'lumotlarni Tozalash

```python
df = df.dropna()

df['Natija'] = (df['Exam_Score'] >= 60).astype(int)

raqamli_ustunlar = ['Hours_Studied', 'Attendance', 'Sleep_Hours',
                     'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']
```

### Ma'lumotlarni tozalash — Har bir qator nima qiladi?

`df = df.dropna()` — Bo'sh (NaN) qiymati bor qatorlarni o'chiradi. Datasetda 3 ta ustunda bo'sh qiymatlar bor edi (Teacher_Quality: 78, Parental_Education_Level: 90, Distance_from_Home: 67). Tozalangandan keyin 6,378 ta talaba qoladi. Agar `fillna()` qilsak — bo'sh joylarni o'rtacha qiymat bilan to'ldiradi, lekin natija aniqligini pasaytirishi mumkin.

`df['Natija'] = (df['Exam_Score'] >= 60).astype(int)` — Yangi ustun yaratadi: agar imtihon balli 60 va undan yuqori bo'lsa 1 (O'tadi), kam bo'lsa 0 (Yiqiladi). `.astype(int)` — True/False ni 1/0 ga aylantiradi. `60` o'rniga `70` qilsak — chegarani oshiramiz, ko'proq talaba "Yiqiladi" guruhiga tushadi.

`raqamli_ustunlar = [...]` — Random Forest uchun faqat raqamli (sonli) ustunlarni tanladik. Matnli ustunlar (`Gender`, `School_Type`) to'g'ridan-to'g'ri ishlatib bo'lmaydi — avval kodlash (LabelEncoder) kerak bo'lardi.

---

## 3-qism: Talaba Natijasini Bashorat Qilish (Random Forest)

```python
X = df[raqamli_ustunlar]
y = df['Natija']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Aniqlik (Accuracy): {accuracy_score(y_test, y_pred)*100:.1f}%")
print(classification_report(y_test, y_pred, target_names=['Yiqiladi', "O'tadi"]))
```

### Random Forest kodi — Har bir qator nima qiladi?

`X = df[raqamli_ustunlar]` — 6 ta xususiyatni (Hours_Studied, Attendance, ...) X o'zgaruvchisiga oladi. Bu "kirish" ma'lumotlari — model shu asosda bashorat qiladi.

`y = df['Natija']` — Maqsad ustuni: 1 (O'tadi) yoki 0 (Yiqiladi). Model aynan shuni bashorat qilishga o'rganadi.

`train_test_split(X, y, test_size=0.2, random_state=42)` — Ma'lumotning 80% ini o'qitishga, 20% ini testga ajratadi. `test_size=0.3` qilsak — 30% test bo'ladi, o'qitish uchun kamroq ma'lumot qoladi. `random_state=42` — har safar bir xil ajratilishni ta'minlaydi (natija takrorlanadi).

`RandomForestClassifier(n_estimators=100, random_state=42)` — 100 ta mustaqil qaror daraxti quriladi. Har biri alohida bashorat qiladi, oxirida ko'pchilikning ovozi g'alaba qiladi (Voting). `50` qilsak — kamroq daraxt, aniqlik tushadi. `500` qilsak — sekin, lekin aniqlik deyarli o'zgarmaydi.

`model.fit(X_train, y_train)` — Model 80% ma'lumot ustida o'rganadi. Har daraxt tasodifiy xususiyatlar va tasodifiy qatorlarni tanlaydi — shuning uchun "Random" deyiladi.

`model.predict(X_test)` — O'rgangan model 20% test ma'lumotiga bashorat beradi. Model bu ma'lumotlarni hech qachon ko'rmagan — shu sababli bu "halol" test.

`accuracy_score(y_test, y_pred)` — Bashorat bilan haqiqiy javobni taqqoslaydi. Natija: **99.0%** — 100 talabadan 99 tasi to'g'ri bashorat qilindi.

`classification_report(...)` — Batafsil hisobot: Precision (aniqlik), Recall (qoplam), F1-score. "Yiqiladi" uchun Recall 29% — 17 ta yiqiladigan talabadan faqat 5 tasi to'g'ri topildi. Bu **Class Imbalance** muammosi — 99% talaba o'tadi, faqat 1% yiqiladi.

---

## 4-qism: Feature Importance (Qaysi omil eng muhim?)

```python
ahamiyat = pd.Series(model.feature_importances_, index=raqamli_ustunlar)
ahamiyat = ahamiyat.sort_values(ascending=True)

plt.figure(figsize=(8, 4))
ahamiyat.plot(kind='barh', color='steelblue')
plt.title("Qaysi omil natijaga ko'proq ta'sir qiladi? (Feature Importance)")
plt.xlabel("Ahamiyat darajasi")
plt.tight_layout()
plt.show()
```

### Feature Importance kodi — Har bir qator nima qiladi?

`model.feature_importances_` — Random Forest o'qitilgandan keyin har bir xususiyatning ahamiyatini hisoblaydi. Qiymat 0 dan 1 gacha. Natijada: `Hours_Studied = 0.29`, `Attendance = 0.25`, `Previous_Scores = 0.19`.

`sort_values(ascending=True)` — Eng kamdan eng ko'pga saralaydi. Grafik pastdan yuqoriga o'sib boradi — eng muhimi tepada.

`kind='barh'` — Gorizontal bar (chiziqli) grafik. `'bar'` qilsak — vertikal bo'ladi, lekin ustun nomlari uzun bo'lgani uchun gorizontal yaxshiroq ko'rinadi.

`figsize=(8, 4)` — Grafik o'lchami. `(12, 6)` qilsak — kattaroq. `(4, 2)` qilsak — juda kichik, yozuvlar ko'rinmaydi.

---

## 5-qism: Talabalarni Guruhlash (K-Means)

```python
klaster_data = df[['Hours_Studied', 'Attendance']].copy()

scaler = StandardScaler()
scaled = scaler.fit_transform(klaster_data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
klaster_data['Guruh'] = kmeans.fit_predict(scaled)

plt.figure(figsize=(9, 5))
sns.scatterplot(x='Hours_Studied', y='Attendance', hue='Guruh',
                palette='viridis', data=klaster_data, s=40, alpha=0.6)
plt.title("Talabalar Segmentatsiyasi (K-Means) — Haqiqiy Dataset")
plt.xlabel("Haftalik O'qish Soati")
plt.ylabel("Davomat (%)")
plt.show()
```

### K-Means kodi — Har bir qator nima qiladi?

`df[['Hours_Studied', 'Attendance']].copy()` — Faqat o'qish soati va davomatni olib, nusxa oladi. `.copy()` — asl jadvalga ta'sir qilmaslik uchun. Bu bo'lmasa — `klaster_data` ga yozgan o'zgarishlar `df` ni ham buzadi.

`StandardScaler()` — Hours_Studied (1-44) va Attendance (60-100) — masshtab farqi bor. Masshtablash hamma raqamni o'rtacha 0, standart og'ish 1 ga tushiradi. Bu bo'lmasa K-Means faqat kattaroq raqamga (Attendance) qarab guruhlab qo'yadi.

`KMeans(n_clusters=3, random_state=42, n_init=10)` — 3 ta guruhga ajratish. `n_clusters=5` qilsak — 5 guruh chiqadi. `n_init=10` — algoritm 10 marta turli boshlang'ich nuqtalardan boshlab, eng yaxshi natijani tanlaydi.

`kmeans.fit_predict(scaled)` — Har talabaga guruh raqami (0, 1, 2) beradi. Natijalar: Guruh 0 (25.7 soat, 73.3% davomat), Guruh 1 (19.5 soat, 91.8%), Guruh 2 (15.1 soat, 71.9% — **xavfli**).

`sns.scatterplot(...)` — Har talaba uchun nuqta chizadi. Rang — guruhni bildiradi. `s=40` — nuqta o'lchami. `alpha=0.6` — shaffoflik (ust-ustga tushganlar ko'rinsin deb).

`palette='viridis'` — Ranglar palatrasi. `'Set1'` qilsak — yorqinroq ranglar. `'coolwarm'` qilsak — sovuq-issiq ranglar.

---

## 6-qism: Kurs Tavsiya Tizimi (Content-Based Filtering)

```python
def kurs_tavsiya(tanlangan_kurs):
    kurslar = pd.DataFrame({
        'ID': [1, 2, 3, 4, 5, 6],
        'Nom': ['Python Asoslari', 'Data Science Python', 'Java Dasturlash',
                'Django Web Python', 'Matematika Analiz', 'Statistika Ehtimollik'],
        'Xususiyat': [
            'Dasturlash Python Boshlangich Kod',
            'Dasturlash Python Data Ilmiy',
            'Dasturlash Java OOP Kod',
            'Dasturlash Python Web Framework',
            'Matematik Analiz Nazariy',
            'Matematik Statistika Ehtimollik'
        ]
    })

    cv = CountVectorizer()
    vektor = cv.fit_transform(kurslar['Xususiyat'])
    oxshashlik = cosine_similarity(vektor)

    indeks = kurslar[kurslar['Nom'] == tanlangan_kurs].index[0]
    natijalar = list(enumerate(oxshashlik[indeks]))
    natijalar = sorted(natijalar, key=lambda x: x[1], reverse=True)
    eng_yaqin = natijalar[1:3]

    topilgan = [i[0] for i in eng_yaqin]
    tavsiyalar = kurslar['Nom'].iloc[topilgan].tolist()
    print(f"Siz '{tanlangan_kurs}' ni tugatdingiz.")
    print(f"✅ Sizga mos keyingi kurslar: {tavsiyalar}")

kurs_tavsiya('Python Asoslari')
kurs_tavsiya('Matematika Analiz')
```

### Tavsiya tizimi kodi — Har bir qator nima qiladi?

`CountVectorizer()` — Har kursning xususiyat matnidagi so'zlarni sanaydi va raqamli vektorga aylantiradi. Masalan: "Dasturlash Python Boshlangich Kod" → `[1, 0, 1, 1, 0, 0, 1, 0]`.

`cv.fit_transform(kurslar['Xususiyat'])` — Barcha kurslar uchun vektorlar matritsasini yaratadi. `fit` — so'zlar lug'atini o'rganadi. `transform` — har kursni shu lug'at asosida vektorga aylantiradi.

`cosine_similarity(vektor)` — 6×6 matritsa qaytaradi. Har element — ikki kurs orasidagi o'xshashlik (0 dan 1 gacha). 1.0 = mutlaqo bir xil. 0.0 = umuman o'xshamas.

`kurslar[kurslar['Nom'] == tanlangan_kurs].index[0]` — Kiritilgan kurs nomini bazadan izlab, qator raqamini topadi.

`sorted(natijalar, key=lambda x: x[1], reverse=True)` — O'xshashlik foizi bo'yicha kamayish tartibida saralaydi. `reverse=False` qilsak — eng kam o'xshashdan boshlaydi (bizga kerak emas).

`natijalar[1:3]` — Birinchi element (`[0]`) o'zining o'zi bilan solishtirilgani (har doim 1.0). Uni o'tkazib, keyingi 2 ta eng o'xshashini olamiz.

---

## 7. NIMA UCHUN AYNAN SHU ALGORITMLAR?

### Random Forest — nima uchun? (Logistic Regression emas)
Logistic Regression faqat chiziqli bog'lanish topadi. Talaba natijasi ko'p omilga nochiziqli bog'liq. Random Forest 100 ta daraxtning umumiy ovoziga qarab qaror qabul qiladi — aniqroq va barqarorroq.

### K-Means — nima uchun? (DBSCAN emas)
Universitetda har talaba biron guruhga kiritilishi shart. DBSCAN "shovqin" deb ba'zilarni guruhsiz qoldiradi — ta'limda ruxsat etilmaydi.

### Content-Based — nima uchun? (Collaborative emas)
Yangi talabaning kurs tarixi yo'q (Cold Start). Content-Based faqat kurs mazmuniga qaraydi — birinchi kundan ishlaydi.

### Cosine Similarity — nima uchun? (Euclidean emas)
Matnli xususiyatlar uchun burchakka qaraydigan Cosine to'g'riroq ishlaydi. Euclidean esa matn uzunligiga bog'liq — noto'g'ri natija berishi mumkin.

---

## 8. TEZKOR SAVOL-JAVOBLAR (Himoya uchun)

**S: Data qayerdan?**
J: Kaggle — "Student Performance Factors" dataseti. 6,607 ta talaba. Litsenziyasi CC0 (ochiq). Link: kaggle.com/datasets/lainguyn123/student-performance-factors

**S: Accuracy 99% — bu haqiqiymi?**
J: Ha, lekin Class Imbalance (sinf nomutanosibligi) bor: 99% talaba o'tadi, faqat 1% yiqiladi. Shuning uchun "Yiqiladi" guruhi uchun Recall atigi 29%. Buni yaxshilash uchun SMOTE (sintetik oversampling) qo'llanilishi mumkin.

**S: Nega 3 guruh? 5 bo'lsa-chi?**
J: 3 ta aniq harakat bor: A'lochiga — Stipendiya, O'rtachaga — Qo'shimcha dars, Xavfliga — Ogohlantirish. 5 guruh = 5 xil strategiya kerak.

**S: Random Forest da 100 ta daraxt. Nega aynan 100?**
J: 50 ta kam — aniqlik tushadi. 500 ta ortiq — sekinlashadi, aniqlik deyarli o'zgarmaydi. 100 — optimal muvozanat.

**S: Feature Importance nima ko'rsatdi?**
J: Eng muhim 3 ta omil: Hours_Studied (29%), Attendance (25%), Previous_Scores (19%). Ya'ni o'qish soati va davomat natijani eng ko'p belgilaydi.

**S: Exam_Score 60 — nega aynan 60?**
J: Universitetlarda 60 ball — minimal o'tish balli. Bu standart akademik chegara.
