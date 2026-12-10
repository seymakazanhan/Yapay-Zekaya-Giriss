
<div align="center">

# 🤖 YZP105: Yapay Zekaya Giriş
### 2026 Yapay Zekâ Ekosistemi, Problem Çözme, Bilgi Temsili ve Makine Öğrenmesi

![Ders Kodu](https://img.shields.io/badge/Ders_Kodu-YZP105-blue?style=for-the-badge&logo=bookstack)
![Dönem](https://img.shields.io/badge/D%C3%B6nem-2026-blueviolet?style=for-the-badge)
![Odak](https://img.shields.io/badge/Odak-AI_Okuryazarl%C4%B1%C4%9F%C4%B1_%26_Temeller-success?style=for-the-badge)
![Durum](https://img.shields.io/badge/Notlar-1--5._Haftalar-orange?style=for-the-badge)

> **"Ana fikir: Araç ezberlemek değil, doğru göreve doğru yapay zekâ yaklaşımını seçmek ve çıktıyı doğrulamaktır."**

</div>

---

## 📑 İçindekiler
- [🌟 Dersin Genel Vizyonu](#-dersin-genel-vizyonu)
- [📅 Hafta 1: 2026 Yapay Zekâ Ekosistemi & AI Okuryazarlığı](#-hafta-1-2026-yapay-zekâ-ekosistemi--ai-okuryazarlığı)
- [🧭 Hafta 2: Problem Çözme, Arama Stratejileri ve AI ile Araştırma](#-hafta-2-problem-çözme-arama-stratejileri-ve-ai-ile-araştırma)
- [🧠 Hafta 3: Bilgi Temsili, Mantık ve LLM Cevap Üretimi](#-hafta-3-bilgi-temsili-mantık-ve-llm-cevap-üretimi)
- [⚙️ Hafta 4: Kural Tabanlı Sistemler ve Uzman Sistemler](#️-hafta-4-kural-tabanlı-sistemler-ve-uzman-sistemler)
- [📊 Hafta 5: Makine Öğrenmesine Giriş (Machine Learning)](#-hafta-5-makine-öğrenmesine-giriş-machine-learning)
- [🛡️ Güvenilir AI Çalışma Akışı (Dönem Boyu Kural)](#-güvenilir-ai-çalışma-akışı-dönem-boyu-kural)

---

## 🌟 Dersin Genel Vizyonu

Bu ders, yapay zekâyı yalnızca *"soru sorulan bir sohbet robotu"* olarak değil; **öğrenmeyi, araştırmayı ve üretimi dönüştüren bir çalışma ortağı** olarak ele alır. Klasik yapay zekâ temelleri (arama, mantık, kurallar, makine öğrenmesi) ile güncel **2026 Üretken AI ve Ajan (Agentic)** ekosistemini birleştirir.

---

## 📅 Hafta 1: 2026 Yapay Zekâ Ekosistemi & AI Okuryazarlığı

### 1. Kavram Hiyerarşisi: AI, ML, DL ve Üretken AI
Yapay zekâ kavramları iç içe geçmiş bir şemsiye gibidir:

```mermaid
graph TD
    A["🌐 Yapay Zekâ (AI)<br/><i>İnsan zekâsı gerektiren görevleri yerine getiren sistemler</i>"] --> B["📈 Makine Öğrenmesi (ML)<br/><i>Veriden örüntü öğrenen algoritmalar</i>"]
    B --> C["🕸️ Derin Öğrenme (DL)<br/><i>Çok katmanlı yapay sinir ağları</i>"]
    C --> D["✨ Üretken Yapay Zekâ (GenAI)<br/><i>Metin, görsel, ses, video ve kod üreten modeller</i>"]
```

### 2. Model, Araç ve Ajan Farkı
* **Model (Motor):** Tahmin veya üretim yapan temel matematiksel sistemdir *(Örn: LLM)*.
* **Araç (Araba):** Modeli kullanıcıya arayüz üzerinden sunan uygulamadır *(Örn: ChatGPT, Claude web arayüzü)*.
* **Ajan (Sürücü):** Belirli bir hedef için plan yapan, araçları kullanan ve adım adım ilerleyen sistemdir *(Örn: Deep Research, Cursor Agent)*.

### 3. 2026 Yapay Zekâ Araç Haritası

| Kategori | Kullanım Amacı | Güncel Araç Örnekleri |
| :--- | :--- | :--- |
| 💬 **Genel Asistanlar** | Soru-cevap, metin düzenleme, beyin fırtınası, dosya analizi | ChatGPT, Claude, Gemini |
| 🔍 **Araştırma Asistanları** | Güncel web tarama, kaynaklı raporlama, PDF/belge sentezi | Deep Research (OpenAI/Gemini), Perplexity, Gemini Notebook |
| 💻 **Kodlama Ajanları** | Kod tabanı okuma, çoklu dosya düzenleme, hata ayıklama | Cursor, Claude Code, GitHub Copilot |
| 🎨 **Multimodal Üretim** | Görsel, ses, müzik, video ve sunum tasarımı | Görsel/Video/Ses Üretim Modelleri |
| 🔒 **Yerel / Açık Modeller** | Veri gizliliği ve kurum içi özelleştirme | Ollama, Hugging Face |

### 4. Güçlü Prompt Bileşenleri
> ❌ **Zayıf Prompt:** *"Yapay zekâyı anlat."*  
> ✅ **Güçlü Prompt:** `[Rol]` Bir AI eğitmeni gibi davran. `[Görev]` Yapay zekâ, ML ve GenAI farkını açıkla. `[Bağlam]` Önlisans 1. sınıf öğrencileri için sade Türkçe kullan. `[Kısıt]` 3 örnek ver. `[Format]` Tablo halinde sun. `[Kontrol]` Hata payı olabilecek yerleri belirt.

---

## 🧭 Hafta 2: Problem Çözme, Arama Stratejileri ve AI ile Araştırma

### 1. Yapay Zekâda Problem Tanımlama
Bir problemi bilgisayara çözmek için **5 temel bileşen** tanımlanır:
$$\text{Problem} = \text{Başlangıç Durumu} + \text{Hedef Durumu} + \text{Eylemler} + \text{Kısıtlar} + \text{Maliyet/Ölçüt}$$

* **Durum Uzayı (State Space):** Başlangıçtan hedefe ulaşırken ortaya çıkabilecek tüm olası durumların kümesidir.

### 2. Arama Stratejileri Karşılaştırması

| Strateji Türü | Algoritma | Çalışma Mantığı | Avantaj & Dezavantaj |
| :--- | :--- | :--- | :--- |
| **Kör Arama** *(Bilgisiz)* | **BFS** *(Genişlik Öncelikli)* | Önce başlangıca en yakın komşuları (kat kat) tarar. | En kısa adımı bulabilir ama **bellek tüketimi yüksektir**. |
| **Kör Arama** *(Bilgisiz)* | **DFS** *(Derinlik Öncelikli)* | Bir yolu sonuna kadar dener, çıkmaza girerse geri döner. | Bellek kullanımı düşüktür ama **yanlış dalda zaman kaybedebilir**. |
| **Sezgisel Arama** *(Heuristic)* | **$A^*$ (A-Star)** | Hem ödenen maliyeti hem hedefe kalan tahmini maliyeti hesaplar. | En verimli yolu bulur; başarı **tahmin kalitesine** bağlıdır. |

> 💡 **$A^*$ Formülü:** $f(n) = g(n) + h(n)$  
> * $g(n)$: Başlangıçtan şu ana kadar ödenen gerçek maliyet  
> * $h(n)$: Hedefe kalan tahmini (sezgisel) maliyet

### 3. Kaynak Güvenilirliği Merdiveni (AI Araştırma)
AI araştırma ajanları (Deep Research vb.) kullanılırken kaynaklar şu hiyerarşiye göre doğrulanmalıdır:
1. 🏛️ **Resmi kurum / ürün dokümanları** *(En güvenilir)*
2. 📚 **Akademik yayınlar / kitaplar**
3. 📰 **Saygın haber kaynakları / sektör raporları**
4. 💬 **Blog / forum / sosyal medya**
5. ⚠️ **Kaynağı belirsiz AI cevabı** *(Doğrulanmadan kullanılmaz)*

---

## 🧠 Hafta 3: Bilgi Temsili, Mantık ve LLM Cevap Üretimi

### 1. Veri, Bilgi ve Temsil
* **Veri:** Ham işaretler *(sayı, piksel, metin, ses)*.
* **Bilgi:** Verinin anlam kazanmış yorumu.
* **Temsil (Representation):** Bilginin bilgisayarın işleyebileceği formata *(sembolik, mantıksal, vektörel, graf)* dönüştürülmesi.

### 2. Önerme Mantığı ve Doğruluk Tablosu
**Önerme:** Kesin olarak **Doğru ($D$)** veya **Yanlış ($Y$)** değeri alabilen yargı cümleleridir *(Soru, emir ve dilek cümleleri önerme değildir)*.

| $A$ | $B$ | $A \land B$ (`AND` / VE) | $A \lor B$ (`OR` / VEYA) | $\neg A$ (`NOT` / DEĞİL) |
| :---: | :---: | :---: | :---: | :---: |
| **D** | **D** | **D** | **D** | **Y** |
| **D** | **Y** | **Y** | **D** | **Y** |
| **Y** | **D** | **Y** | **D** | **D** |
| **Y** | **Y** | **Y** | **Y** | **D** |

### 3. Modern LLM Nasıl Cevap Üretir?
Büyük Dil Modelleri (LLM) bir **"bilgi kutusu" (veritabanı) gibi çalışmaz**. Metni **Token** adı verilen küçük parçalara böler ve bağlamdaki örüntülere bakarak *en olası bir sonraki token'ı* tahmin eder.

```mermaid
flowchart LR
    P[📝 Prompt<br/>Kullanıcı İsteği] --> C[🗂️ Bağlam<br/>Sohbet + Dosyalar]
    C --> M[🧠 Model<br/>Öğrenilmiş Örüntüler]
    M --> O[💬 Çıktı<br/>Olasılıksal Tahmin]
```

> ⚠️ **Halüsinasyon Riski:** Model akıcı cümle kurar ama bazen gerçeğe uymayan bilgi üretebilir. (**Çin Odası Argümanı:** Sembolleri doğru işlemek, gerçek anlamda "anlamak" demek değildir.)

---

## ⚙️ Hafta 4: Kural Tabanlı Sistemler ve Uzman Sistemler

### 1. IF-THEN Mantığı ve Uzman Sistem Mimarisi
Uzman sistemler, belirli bir alandaki *(tıp, arıza teşhisi, finans)* insan uzman bilgisini açık kurallara dönüştürür.

$$\text{Uzman Sistem} = \text{Bilgi Tabanı} + \text{Çıkarım Motoru} + \text{Açıklama Modülü}$$

* **Bilgi Tabanı (Knowledge Base):** Olgular (facts) ve `IF-THEN` kurallarının saklandığı yer.
* **Çıkarım Motoru (Inference Engine):** Olgularla kuralları eşleştirip sonuç üreten mekanizma.
* **Açıklama Modülü:** *"Bu kararı neden verdim?"* sorusunu yanıtlayarak **açıklanabilirlik (Explainability)** sağlar.

### 2. İleri Zincirleme vs. Geri Zincirleme

```mermaid
graph LR
    subgraph Ileri["➡️ İleri Zincirleme (Veriden Sonuca)"]
        O1[Olgular: Ateş + Öksürük] --> K1[Kurallar] --> S1[Sonuç: Doktora Yönlendir]
    end
    subgraph Geri["⬅️ Geri Zincirleme (Hedeften Kanıta)"]
        H2[Hipotez: Öğrenci Riskli mi?] --> K2[Gerekli Koşullar] --> C2[Kanıt Kontrolü: Not < 50 ve Devamsızlık]
    end
```

### 3. Kural Tabanlı Sistemler vs. Makine Öğrenmesi

| Özellik | Kural Tabanlı Sistemler | Makine Öğrenmesi (ML) | Hibrit Yaklaşım *(Modern AI)* |
| :--- | :--- | :--- | :--- |
| **Bilgi Kaynağı** | Kuralı insan/uzman yazar | Örüntüyü veriden öğrenir | Kurallar + Model + Kontrol |
| **Güçlü Yönü** | Açıklanabilirlik ve izlenebilirlik | Esneklik, büyük veride ölçeklenme | Güvenli ve akıllı iş akışları *(RAG, Guardrails)* |
| **Zayıf Yönü** | İstisnalar arttıkça bakımı zorlaşır | Karar mekanizması "kara kutu" olabilir | Kurulum ve tasarım maliyeti |

---

## 📊 Hafta 5: Makine Öğrenmesine Giriş (Machine Learning)

### 1. Temel Kavramlar
* **Veri (Data):** Eğitimde kullanılan örnekler kümesi.
* **Özellik (Feature - $X$):** Örneği tanımlayan ölçülebilir girdiler *(Örn: Devamsızlık sayısı, ödev puanı)*.
* **Etiket (Label - $y$):** Modelin tahmin etmesini istediğimiz doğru cevap *(Örn: Geçti / Kaldı)*.
* **Model:** Özellikler ile etiket arasındaki matematiksel örüntüyü öğrenen yapı.

### 2. Makine Öğrenmesi Türleri

```mermaid
mindmap
  root((Makine Öğrenmesi))
    Denetimli Öğrenme
      Etiketli veri vardır
      Sınıflandırma (Kategori: Spam/Değil)
      Regresyon (Sayısal: Ev Fiyatı)
    Denetimsiz Öğrenme
      Etiket yoktur
      Kümeleme (Müşteri/Öğrenci segmentasyonu)
      Anomali Tespiti
    Yarı / Öz-Denetimli
      Az etiket + Çok veri
      LLM ön eğitim mantığı
    Pekiştirmeli Öğrenme
      Ajan, Çevre, Eylem
      Ödül / Ceza mekanizması (Robotik)
```

### 3. Uçtan Uca ML Süreci ve Veri Bölünmesi
Veri setinin tamamıyla model eğitip aynı veriyle test yapmak **ezberlemeye (Overfitting)** yol açar. Gerçek başarı, modelin **hiç görmediği** verideki genelleme gücüyle ölçülür.

```mermaid
flowchart LR
    D1[1. Veri Topla] --> D2[2. Veriyi Hazırla]
    D2 --> D3[3. Böl: Eğitim / Doğrulama / Test]
    D3 --> D4[4. Modeli Eğit]
    D4 --> D5[5. Test Et & Değerlendir]
    D5 --> D6[6. Kullanıma Al]
```

* **Overfitting (Aşırı Öğrenme):** Model eğitim verisini ezberler, yeni veride başarısız olur.
* **Genelleme (Generalization):** Modelin yeni örneklerde de yüksek başarı göstermesidir *(Asıl hedef)*.

### 4. Temel Başarı Metrikleri
* **Accuracy (Doğruluk):** Tüm tahminler içindeki doğru tahmin oranı.
* **Precision (Kesinlik):** *"Pozitif"* dediğimiz tahminlerin ne kadarı gerçekten pozitif?
* **Recall (Duyarlılık):** Gerçek pozitiflerin ne kadarını yakalayabildik?
* **F1-Score:** Precision ve Recall metriklerinin harmonik ortalaması (dengesi).

---

## 🛡️ Güvenilir AI Çalışma Akışı (Dönem Boyu Kural)

> **"AI çıktısı nihai ürün değil, kontrol edilmesi gereken ilk taslaktır. Son sorumluluk her zaman kullanıcıdadır."**

```mermaid
flowchart LR
    S1["1️⃣ SOR<br/>Görevi açık tanımla"] --> S2["2️⃣ ÜRET<br/>AI'dan ilk taslağı al"]
    S2 --> S3["3️⃣ KONTROL ET<br/>Kaynak, doğruluk, gizlilik"]
    S3 --> S4["4️⃣ DÜZENLE<br/>Kendi cümlenle son hal ver"]
    S4 --> S5["5️⃣ BELİRT<br/>AI kullanımını şeffafça açıkla"]
```

### ✅ Çıktı Değerlendirme Kontrol Listesi (5 Kriter)
1. **Doğruluk:** Bilgi gerçek mi, halüsinasyon var mı?
2. **Kaynak:** İddialar güvenilir kaynaklara dayanıyor mu?
3. **Uygunluk:** Hedef kitleye ve verilen kısıtlara uygun mu?
4. **Kullanılabilirlik:** Doğrudan işe dönüşebilir nitelikte mi?
5. **Güvenlik & Gizlilik:** Kişisel veri (KVKK) veya telif ihlali içeriyor mu?

---
<div align="center">
  <sub>📚 <b>YZP105 - Yapay Zekaya Giriş</b> dersi kapsamında hazırlanmış kişisel ders notlarıdır.</sub>
</div>
