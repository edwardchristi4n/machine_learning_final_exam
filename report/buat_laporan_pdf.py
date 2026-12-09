"""Membuat report/Laporan_UAS.pdf (laporan gabungan Proyek A Klasifikasi + Proyek B Regresi).

Isi laporan mengikuti Spesifikasi Soal UAS §6 dan Panduan Klasifikasi §8 / Panduan Regresi §6:
sumber data & alasan framework, pilihan fitur/target, masalah data & cleaning, EDA, distribusi
kelas, perbandingan model, tabel metrik, grafik evaluasi, contoh salah prediksi/error,
keterbatasan, kontribusi anggota, serta tautan repository dan aplikasi.

Semua angka dan grafik DIBACA dari file yang sudah disimpan notebook (folder
figures_and_outputs/ dan models/model_card_*.json), jadi laporan selalu sama dengan hasil
notebook terakhir. Beberapa angka yang hanya tercetak di output notebook (tidak disimpan ke
CSV) dikumpulkan di ANGKA_NOTEBOOK beserta nomor selnya.

Cara menjalankan (dari folder utama proyek, setelah kedua notebook di-Run All):
    pip install reportlab
    python report/buat_laporan_pdf.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT = PROJECT_DIR / "figures_and_outputs"
MODEL_DIR = PROJECT_DIR / "models"
FILE_PDF = PROJECT_DIR / "report" / "Laporan_UAS.pdf"

# Angka yang hanya tercetak di output notebook (tidak tersimpan sebagai CSV).
ANGKA_NOTEBOOK = {
    "ks_p_regresi": 0.811,                 # Notebook B, B4.2: uji KS sebaran IPK train vs test
    "permutasi_p_regresi": 0.29,           # Notebook B, B5.4: uji permutasi RF (100 permutasi)
    "boot_reg_ci": (-0.029, 0.007),        # Notebook B, B6.1: CI 95% selisih MAE RF - baseline
    "boot_klf_ci": (-0.034, 0.097),        # Notebook A, A6.1: CI 95% selisih macro-F1 SVM - RF
    "rcv_svm_f1": 0.60,                    # Eksplorasi tambahan: CV berulang 5x10 di data train
}

# ----------------------------------------------------------------------------------------------
# Huruf: Calibri (Windows) -> padanan di Linux -> Helvetica bawaan
# ----------------------------------------------------------------------------------------------
KANDIDAT_FONT = [
    ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/calibrii.ttf"),
    ("/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf", "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf",
     "/usr/share/fonts/truetype/crosextra/Carlito-Italic.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
]
HURUF, HURUF_TEBAL, HURUF_MIRING = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
for biasa, tebal, miring in KANDIDAT_FONT:
    if all(Path(p).exists() for p in (biasa, tebal, miring)):
        pdfmetrics.registerFont(TTFont("Isi", biasa))
        pdfmetrics.registerFont(TTFont("Isi-Tebal", tebal))
        pdfmetrics.registerFont(TTFont("Isi-Miring", miring))
        pdfmetrics.registerFontFamily("Isi", normal="Isi", bold="Isi-Tebal", italic="Isi-Miring")
        HURUF, HURUF_TEBAL, HURUF_MIRING = "Isi", "Isi-Tebal", "Isi-Miring"
        break

NAVY = colors.HexColor("#15233B")
ORANYE = colors.HexColor("#E25C10")
ABU = colors.HexColor("#5B6B82")
GARIS = colors.HexColor("#D5DBE5")
LATAR = colors.HexColor("#F3F5F9")

S = {
    "judul": ParagraphStyle("judul", fontName=HURUF_TEBAL, fontSize=19, leading=23, textColor=NAVY, spaceAfter=2),
    "subjudul": ParagraphStyle("subjudul", fontName=HURUF, fontSize=12, leading=15, textColor=ABU, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName=HURUF_TEBAL, fontSize=13.5, leading=17, textColor=NAVY, spaceBefore=9, spaceAfter=4, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=HURUF_TEBAL, fontSize=11.5, leading=14.5, textColor=NAVY, spaceBefore=6, spaceAfter=2, keepWithNext=1),
    "isi": ParagraphStyle("isi", fontName=HURUF, fontSize=11, leading=14.3, alignment=TA_LEFT, spaceAfter=4),
    "poin": ParagraphStyle("poin", fontName=HURUF, fontSize=11, leading=14.3, leftIndent=12, bulletIndent=2, spaceAfter=1.5),
    "keterangan": ParagraphStyle("keterangan", fontName=HURUF_MIRING, fontSize=9.5, leading=12, textColor=ABU,
                                 alignment=TA_CENTER, spaceBefore=1, spaceAfter=6),
    "sel": ParagraphStyle("sel", fontName=HURUF, fontSize=9.5, leading=11.5),
    "sel_tebal": ParagraphStyle("sel_tebal", fontName=HURUF_TEBAL, fontSize=9.5, leading=11.5, textColor=colors.white),
}
LEBAR = A4[0] - 4 * cm   # lebar area isi (margin kiri/kanan 2 cm)


# ----------------------------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------------------------
def p(teks, gaya="isi"):
    return Paragraph(teks, S[gaya])


def poin(daftar):
    return [Paragraph(t, S["poin"], bulletText="•") for t in daftar]


def angka(x, d=2):
    """Format angka gaya Indonesia (koma desimal)."""
    teks = f"{x:.{d}f}"
    if float(teks) == 0:
        teks = f"{0:.{d}f}"          # hindari "-0,00"
    return teks.replace(".", ",")


def persen(x, d=1):
    return f"{angka(x, d)}%"


def tabel(baris, lebar_kolom=None, rata_kanan_mulai=1):
    """Tabel dengan baris judul navy; baris berikutnya bergantian putih/abu muda."""
    data = [[Paragraph(str(c), S["sel_tebal"]) for c in baris[0]]]
    data += [[Paragraph(str(c), S["sel"]) for c in r] for r in baris[1:]]
    t = Table(data, colWidths=lebar_kolom, repeatRows=1, hAlign="LEFT")
    gaya = [("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, GARIS),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for i in range(2, len(data), 2):
        gaya.append(("BACKGROUND", (0, i), (-1, i), LATAR))
    t.setStyle(TableStyle(gaya))
    return t


def gambar(nama_file, lebar_cm, keterangan=None, potong=None, satukan=True):
    """Sisipkan grafik dari figures_and_outputs/ dengan rasio asli; `potong` = (kiri, atas, kanan, bawah) piksel."""
    path = OUT / nama_file
    if potong:
        from PIL import Image as PILImage
        img = PILImage.open(path).crop(potong)
        path = Path(FILE_PDF.parent / f"_potong_{nama_file}")
        img.save(path)
        FILE_SEMENTARA.append(path)
    lebar_px, tinggi_px = ImageReader(str(path)).getSize()
    lebar = lebar_cm * cm
    isi = [Image(str(path), width=lebar, height=lebar * tinggi_px / lebar_px)]
    if keterangan:
        isi.append(p(keterangan, "keterangan"))
    return KeepTogether(isi) if satukan else isi[0]


def baca(nama, **kw):
    return pd.read_csv(OUT / nama, **kw)


def baca_anggota():
    """Ambil nama/NPM, pembagian tugas, dan tautan dari anggota_dan_tautan.txt."""
    teks = (PROJECT_DIR / "anggota_dan_tautan.txt").read_text(encoding="utf-8")
    anggota = re.findall(r"^\s*\d+\.\s*(.+?)\s*-\s*(\d+)\s*$", teks, flags=re.M)
    tugas = dict(re.findall(r"^\s*-\s*(\w+)\s*:\s*(.+?)\s*$", teks, flags=re.M))
    repo = re.search(r"Repository kode\s*:\s*(\S*)", teks)
    app = re.search(r"Aplikasi Streamlit\s*:\s*(\S*)", teks)
    return anggota, tugas, (repo.group(1) if repo else ""), (app.group(1) if app else "")


FILE_SEMENTARA = []


def nomor_halaman(canvas, doc):
    canvas.saveState()
    canvas.setFont(HURUF, 8.5)
    canvas.setFillColor(ABU)
    canvas.drawString(2 * cm, 1.2 * cm, "Laporan UAS Pembelajaran Mesin - Kelompok KelpAdam")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Halaman {doc.page}")
    canvas.setStrokeColor(ORANYE)
    canvas.setLineWidth(1.2)
    canvas.line(2 * cm, A4[1] - 1.35 * cm, A4[0] - 2 * cm, A4[1] - 1.35 * cm)
    canvas.restoreState()


# ----------------------------------------------------------------------------------------------
# Baca semua hasil notebook
# ----------------------------------------------------------------------------------------------
card_a = json.loads((MODEL_DIR / "model_card_klasifikasi.json").read_text(encoding="utf-8"))
card_b = json.loads((MODEL_DIR / "model_card_regresi.json").read_text(encoding="utf-8"))

a_dist = baca("A3_1_distribusi_label.csv")
a_gap = baca("A3_2_selisih_skor_per_label.csv", index_col=0)
a_cv = baca("A5_4_perbandingan_cv.csv", index_col=0)
a_test = baca("A6_1_metrik_test.csv", index_col=0)
a_kelas = baca("A6_1_laporan_per_kelas_svm.csv", index_col=0)
a_salah = baca("A6_3_contoh_salah_prediksi_svm.csv")
a_audit = baca("A1_tabel_audit_skor_label.csv")
a_errgap = baca("A6_4_kesalahan_vs_selisih_skor.csv", header=[0, 1], index_col=0)

b_kondisi = baca("B3_1_kondisi_bermasalah.csv")
b_stat = baca("B3_2_statistik_ipk.csv", index_col=0)["IPK"]
b_kor = baca("B3_4_korelasi_fitur_ipk.csv")
b_cv = baca("B5_5_perbandingan_cv.csv", index_col=0)
b_test = baca("B6_1_metrik_test.csv", index_col=0)
b_kel = baca("B6_4_error_per_kelompok_ipk.csv")
b_top = baca("B6_5_lima_error_terbesar.csv")

anggota, tugas, url_repo, url_app = baca_anggota()

n_total = int(a_dist["jumlah"].sum())
kelas_besar = a_dist.loc[a_dist["jumlah"].idxmax()]
kelas_kecil = a_dist.loc[a_dist["jumlah"].idxmin()]
rasio = kelas_besar["jumlah"] / kelas_kecil["jumlah"]
n_tipis = int(a_gap.loc[["0", "1"]].to_numpy().sum())
n_salah_svm = int(a_test.loc["SVM (tuning)", "jumlah salah (dari 39)"])
salah_seri = int(((a_salah["label asli"] == "Seri") | (a_salah["tebakan SVM"] == "Seri")).sum())
salah_tipis = int((a_salah["selisih tertinggi - kedua"] <= 1).sum())
n_ipk_keluar = int(b_kondisi["baris_dikeluarkan"].sum())
rho_maks = b_kor["rho"].abs().max()
q_min = b_kor["q_FDR"].min()

# ----------------------------------------------------------------------------------------------
# Susun isi laporan
# ----------------------------------------------------------------------------------------------
isi = []

# ---------- Kepala laporan ----------
isi += [p("Laporan UAS Pembelajaran Mesin", "judul"),
        p("Klasifikasi Preferensi Belajar VARK dan Regresi IPK · Kelompok KelpAdam · Gasal 2026/2027", "subjudul")]
isi.append(tabel([["Nama anggota", "NPM"]] + [[n, npm] for n, npm in anggota], [LEBAR * 0.7, LEBAR * 0.3]))
isi.append(Spacer(1, 4))
isi.append(p(f"<b>Repository kode:</b> {url_repo or '(belum diisi)'}<br/>"
             f"<b>Aplikasi Streamlit:</b> {url_app or '(belum diisi; lihat anggota_dan_tautan.txt)'}"))

# ---------- 1. Data, framework, fitur & target ----------
isi.append(p("1. Sumber data, framework, dan pilihan fitur/target", "h1"))
isi.append(p(
    f"Data berasal dari survei resmi mata kuliah yang dibagikan dosen setelah periode pengisian ditutup "
    f"(<i>Survei_Gaya_Belajar_IPS_IPK_NO_PII</i>). Kedua proyek memakai hasil cleaning UTS, yaitu "
    f"<i>KelpAdam_survey_prepared.csv</i> ({n_total} responden). Kami memilih framework <b>VARK</b> untuk kedua proyek "
    "karena tiga alasan: (1) formatnya pilihan jamak, sehingga tidak terpengaruh responden yang menjawab lurus "
    f"(straightliner) pada skala Likert; (2) kelasnya cukup seimbang (rasio terbanyak : tersedikit {angka(rasio, 1)}); "
    "(3) satu skema input bisa dipakai untuk dua tab aplikasi. Pilihan ini sudah dikonsultasikan dan disetujui dosen."))
isi.append(tabel([
    ["Komponen", "Proyek A - Klasifikasi", "Proyek B - Regresi"],
    ["Fitur X", "64 indikator 0/1: 16 skenario × 4 opsi (A = Visual, B = Aural, C = Read/Write, D = Kinesthetic)",
     "64 indikator yang sama"],
    ["Target y", "VARK_label: modalitas dengan skor tertinggi yang unik; jika ada skor tertinggi yang sama → Seri",
     "IPK numerik skala 0-4 (bukan kategori)"],
    ["Kolom dikeluarkan", "ID, IPS & IPK, 88 item Likert framework lain, skor V/A/R/K (penyusun label), label framework lain, flag kualitas",
     "ID, IPS, 88 item Likert, skor & label VARK, flag kualitas"],
], [LEBAR * 0.17, LEBAR * 0.45, LEBAR * 0.38]))
isi.append(p("Skor V/A/R/K sengaja tidak dipakai sebagai fitur karena label dihitung langsung dari skor itu. "
             "Kalau dimasukkan, model hanya menyalin jawaban (data leakage).", "isi"))

# ---------- 2. Masalah data & cleaning ----------
isi.append(p("2. Masalah data dan keputusan cleaning", "h1"))
baris_kondisi = [["Kondisi", "Jumlah", "Keputusan"]]
for _, r in b_kondisi[b_kondisi["jumlah"] > 0].iterrows():
    baris_kondisi.append([r["kondisi"].replace("IPK kosong: ", "IPK kosong - "), int(r["jumlah"]), r["keputusan"]])
isi.append(tabel(baris_kondisi, [LEBAR * 0.5, LEBAR * 0.12, LEBAR * 0.38]))
isi.append(p(
    f"Untuk klasifikasi, semua {n_total} baris dipertahankan: tidak ada skenario kosong, tidak ada teks jawaban "
    "di luar opsi resmi, dan tidak ada label kosong. Untuk regresi, "
    f"<b>{n_ipk_keluar} responden tanpa IPK dikeluarkan dan tidak diimputasi</b>, karena mengisi target dengan "
    "rata-rata sama saja dengan mengarang jawaban yang ingin diprediksi. Hasilnya "
    f"{int(b_stat['n'])} baris. IPK ekstrem rendah dan straightliner tetap dipertahankan karena nilainya sah "
    "dan jawaban VARK-nya tetap bervariasi. Pengodean teks jawaban ke 64 indikator diverifikasi ulang: hasilnya identik "
    "dengan kolom UTS untuk semua baris."))

# ---------- 3. Proyek A ----------
isi.append(p("3. Proyek A - Klasifikasi preferensi belajar VARK", "h1"))
isi.append(p("3.1 Verifikasi label dan distribusi kelas", "h2"))
contoh_id = [i for i in [4, 1, 81, 55] if i in set(a_audit["ID"])]
baris_audit = [["ID", "Skor V", "Skor A", "Skor R", "Skor K", "Selisih 1-2", "Label"]]
for i in contoh_id:
    r = a_audit[a_audit["ID"] == i].iloc[0]
    baris_audit.append([i, r["skor_V"], r["skor_A"], r["skor_R"], r["skor_K"], r["selisih_tertinggi_kedua"], r["VARK_label"]])
isi.append(p("Label dihitung ulang dari 64 indikator dan dicocokkan dengan label UTS untuk seluruh responden (semua sama). "
             "Beberapa contoh hitungan manual:"))
isi.append(tabel(baris_audit, [LEBAR * 0.1] + [LEBAR * 0.12] * 4 + [LEBAR * 0.16, LEBAR * 0.26]))
isi.append(Spacer(1, 5))
isi.append(gambar("A3_1_distribusi_label.png", 13.5,
                  f"Gambar 1. Distribusi label VARK (n = {n_total}). Kelas terbanyak {kelas_besar['VARK_label']} "
                  f"({persen(kelas_besar['persen'])}), tersedikit {kelas_kecil['VARK_label']} ({persen(kelas_kecil['persen'])})."))
isi.append(p(
    f"Kelas tidak seimbang secara ringan (rasio {angka(rasio, 1)}). Dampaknya pada modeling: (1) split memakai "
    "<b>stratifikasi</b> agar proporsi kelas di train dan test sama; (2) metrik utama <b>macro-F1</b>, karena accuracy "
    "bisa terlihat tinggi walau kelas kecil selalu salah; (3) <b>class_weight</b> ikut dicoba saat tuning. Selain itu, "
    f"{n_tipis} dari {n_total} responden ({persen(100 * n_tipis / n_total, 0)}) punya selisih skor modalitas terkuat "
    "dan kedua hanya 0-1. Responden seperti ini berada di perbatasan kelas, jadi kami perkirakan merekalah yang paling sering salah diprediksi."))

isi.append(p("3.2 Split, pipeline, dan perbandingan tiga pendekatan", "h2"))
isi.append(p(
    f"Data dibagi 80:20 (<b>{card_a['data']['n_train']} train, {card_a['data']['n_test']} test</b>, random_state = 42, "
    "stratify = label). Semua model memakai split yang sama. Pemilihan model memakai <b>5-fold StratifiedKFold</b> "
    "di data train saja. Lima lipatan dipilih karena tiap lipatan validasi masih berisi sekitar 31 orang, cukup untuk "
    "memuat semua kelas, sedangkan 10 lipatan menyisakan hanya 2-3 orang Seri per lipatan. StandardScaler untuk SVM "
    "berada di dalam Pipeline, jadi di-fit ulang di tiap lipatan dan tidak pernah melihat data validasi atau test. "
    "Tuning memakai GridSearchCV: SVM 40 kombinasi (kernel linear/rbf, C, gamma, class_weight) dan Random Forest "
    "24 kombinasi (max_depth, min_samples_leaf, max_features, class_weight; 500 pohon). Aturan pemilihan ditulis "
    "sebelum test dibuka: model dengan macro-F1 CV tertinggi."))
urut_a = ["Baseline (kelas terbanyak)", "SVM (tuning)", "Random Forest (tuning)"]
baris_a = [["Model", "Macro-F1 CV", "Macro-F1 train", "Accuracy test", "Macro-F1 test", "Salah (dari 39)"]]
for m in urut_a:
    baris_a.append([m, angka(a_cv.loc[m, "macro-F1 CV"], 3), angka(a_cv.loc[m, "macro-F1 train"], 3),
                    angka(a_test.loc[m, "accuracy test"], 3), angka(a_test.loc[m, "macro-F1 test"], 3),
                    int(a_test.loc[m, "jumlah salah (dari 39)"])])
isi.append(tabel(baris_a, [LEBAR * 0.3] + [LEBAR * 0.14] * 5))
pa = card_a["parameter"]
isi.append(p(
    f"<b>Model terpilih: SVM</b> (kernel {pa['kernel']}, C = {pa['C']}, gamma = {pa['gamma']}, "
    f"class_weight = {pa['class_weight']}). Random Forest terbaik memakai min_samples_leaf = 2, max_features = sqrt, "
    f"class_weight = balanced. Di data test, SVM unggul tipis atas Random Forest, tetapi selang kepercayaan 95% "
    f"bootstrap selisih macro-F1 SVM − RF adalah {angka(ANGKA_NOTEBOOK['boot_klf_ci'][0], 3)} s.d. "
    f"+{angka(ANGKA_NOTEBOOK['boot_klf_ci'][1], 3)}, artinya keduanya praktis setara. Keduanya jauh di atas baseline."))

isi.append(KeepTogether([p("3.3 Evaluasi dan analisis kesalahan", "h2"),
                         gambar("A6_2_confusion_matrix.png", 15.5,
                                "Gambar 2. Confusion matrix data test. Diagonal = benar. Kesalahan menumpuk di baris/kolom Seri.")]))
baris_kelas = [["Kelas", "Precision", "Recall", "F1", "Jumlah di test"]]
for k, r in a_kelas.iterrows():
    baris_kelas.append([k, angka(r["precision"]), angka(r["recall"]), angka(r["f1-score"]), int(r["support"])])
tab_kelas = tabel(baris_kelas, [2.4 * cm, 1.55 * cm, 1.3 * cm, 1.1 * cm, 1.95 * cm])
gbr_gap = gambar("A6_4_kesalahan_vs_selisih_skor.png", 8.4, satukan=False)
isi.append(Table([[tab_kelas, gbr_gap]], colWidths=[8.5 * cm, LEBAR - 8.5 * cm],
                 style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
isi.append(p("Kiri: metrik per kelas SVM di data test. Kanan (Gambar 3): persentase salah prediksi menurut selisih skor "
             "modalitas terkuat dan kedua.", "keterangan"))
eg = a_errgap
isi.append(p(
    f"SVM salah {n_salah_svm} kali dari 39. Polanya jelas: <b>{salah_seri} dari {n_salah_svm} kesalahan melibatkan kelas Seri</b> "
    f"(F1 Seri hanya {angka(a_kelas.loc['Seri', 'f1-score'])}, sedangkan Visual {angka(a_kelas.loc['Visual', 'f1-score'])}), "
    f"dan <b>{salah_tipis} dari {n_salah_svm}</b> terjadi pada responden dengan selisih skor 0-1. Grafik kanan "
    f"menunjukkan persentase salah SVM di CV train turun dari {angka(eg.iloc[0, 2], 0)}% (Seri) menjadi "
    f"{angka(eg.iloc[3, 2], 0)}% pada responden yang menang jelas (selisih ≥ 4). Seri sulit karena bukan kelompok dengan pola "
    "jawaban khas, melainkan kondisi ketika dua modalitas kebetulan sama kuat. Satu centang lebih atau kurang bisa mengubah label."))
r0 = a_salah.iloc[0]
isi.append(p(
    f"<b>Contoh salah prediksi:</b> responden ID {int(r0['ID'])} berlabel {r0['label asli']} dengan skor V/A/R/K = "
    f"{r0['skor V']}/{r0['skor A']}/{r0['skor R']}/{r0['skor K']}. Skor Aural dan Kinesthetic seri, tetapi SVM menebak "
    f"{r0['tebakan SVM']}. Model melihat pola condong ke salah satu modalitas, padahal aturan label menuntut skor yang benar-benar sama."))

# ---------- 4. Proyek B ----------
isi.append(p("4. Proyek B - Regresi IPK", "h1"))
isi.append(p("4.1 EDA target dan hubungan fitur-IPK", "h2"))
isi.append(KeepTogether([Table([[gambar("B3_2_distribusi_ipk.png", 8.1, satukan=False), gambar("B3_4_hubungan_fitur_ipk.png", 8.1, potong=(0, 62, 820, 672), satukan=False)]],
                 colWidths=[LEBAR / 2, LEBAR / 2], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
p(f"Gambar 4. Kiri: distribusi IPK (n = {int(b_stat['n'])}). Kanan: korelasi Spearman tiap indikator dengan IPK, "
             "diurutkan (oranye = p &lt; 0,05 sebelum koreksi).", "keterangan")]))
isi.append(p(
    f"IPK terkumpul di nilai tinggi: rata-rata {angka(b_stat['rata-rata'])}, median {angka(b_stat['median'])}, "
    f"{persen(b_stat['% IPK >= 3,00'], 0)} responden ber-IPK ≥ 3,00, dan ekor panjang ke kiri (skewness "
    f"{angka(b_stat['skewness'])}, {int(b_stat['jumlah ekstrem bawah'])} nilai ekstrem rendah). Hubungan fitur dengan IPK "
    f"sangat lemah: korelasi terbesar hanya |rho| = {angka(rho_maks)}, dan setelah koreksi banyak uji (FDR) tidak ada yang "
    f"signifikan (q terkecil {angka(q_min)}). Jadi sejak EDA sudah terlihat bahwa jawaban VARK kemungkinan besar sulit memprediksi IPK."))

isi.append(p("4.2 Split, pipeline, dan perbandingan model", "h2"))
pb = card_b["parameter"]
isi.append(p(
    f"Split 80:20 (<b>{card_b['data']['n_train']} train, {card_b['data']['n_test']} test</b>, random_state = 42). "
    "Split tidak distratifikasi karena target kontinu. Sebagai gantinya, kemiripan sebaran IPK train dan test dicek dengan "
    f"uji KS (p = {angka(ANGKA_NOTEBOOK['ks_p_regresi'], 2)}, mirip). Model dipilih dengan <b>5-fold KFold</b> di data train dan "
    "<b>MAE</b> sebagai metrik utama, karena satuannya langsung poin IPK dan tidak terlalu dipengaruhi beberapa nilai ekstrem. "
    "Linear Regression memakai StandardScaler di dalam Pipeline. Random Forest di-tuning dengan GridSearchCV 30 kombinasi "
    "(min_samples_leaf, max_features, max_depth). Ridge ditambahkan sebagai pembanding opsional untuk melihat efek regularisasi."))
urut_b = ["Baseline (rata-rata)", "Linear Regression", "Random Forest (tuning)", "Ridge (opsional)"]
baris_b = [["Model", "MAE CV", "R² train", "MAE test", "RMSE test", "R² test"]]
for m in urut_b:
    baris_b.append([m, angka(b_cv.loc[m, "MAE CV"], 3), angka(b_test.loc[m, "R2 train"], 2),
                    angka(b_test.loc[m, "MAE test"], 3), angka(b_test.loc[m, "RMSE test"], 3), angka(b_test.loc[m, "R2 test"], 2)])
isi.append(tabel(baris_b, [LEBAR * 0.3] + [LEBAR * 0.14] * 5))
lr_luar = int(b_test.loc["Linear Regression", "tebakan di luar 0-4"])
isi.append(p(
    f"<b>Model terpilih: Random Forest</b> ({pb['n_estimators']} pohon, min_samples_leaf = {pb['min_samples_leaf']}, "
    f"max_features = {pb['max_features']}, max_depth = {pb['max_depth']}). Linear Regression overfitting berat: R² train "
    f"{angka(b_test.loc['Linear Regression', 'R2 train'])} tetapi R² CV {angka(b_cv.loc['Linear Regression', 'R2 CV'])}, dan "
    f"{lr_luar} prediksinya di test melewati IPK 4. Random Forest dengan daun minimal 3 sampel dan kedalaman 5 lebih stabil, "
    f"tetapi MAE-nya praktis sama dengan baseline. Uji permutasi memberi p = {angka(ANGKA_NOTEBOOK['permutasi_p_regresi'])}, "
    f"dan selang kepercayaan bootstrap selisih MAE RF − baseline adalah {angka(ANGKA_NOTEBOOK['boot_reg_ci'][0], 3)} s.d. "
    f"+{angka(ANGKA_NOTEBOOK['boot_reg_ci'][1], 3)} (mencakup nol)."))

isi.append(p("4.3 Grafik evaluasi dan analisis error", "h2"))
isi.append(gambar("B6_2_aktual_vs_prediksi.png", 16.5,
                  "Gambar 5. IPK aktual vs prediksi di data test. Garis hitam = prediksi sempurna; titik-titik RF mendatar di sekitar rata-rata."))
baris_kel = [["Kelompok IPK", "n", "MAE baseline", "MAE LR", "MAE RF"]]
for _, r in b_kel.iterrows():
    baris_kel.append([r["kelompok"], int(r["n"]), angka(r["MAE Baseline (rata-rata)"], 3),
                      angka(r["MAE Linear Regression"], 3), angka(r["MAE Random Forest (tuning)"], 3)])
isi.append(tabel(baris_kel, [LEBAR * 0.28, LEBAR * 0.1, LEBAR * 0.2, LEBAR * 0.2, LEBAR * 0.2]))
t0 = b_top.iloc[0]
isi.append(p(
    f"Prediksi Random Forest hampir selalu sekitar {angka(card_b['ipk_train']['rata_rata'])}, sehingga error terbesar ada di "
    f"mahasiswa ber-IPK rendah (MAE RF {angka(b_kel.iloc[0]['MAE Random Forest (tuning)'], 2)} untuk IPK &lt; 3,00). "
    f"Contoh: responden ID {int(t0['ID'])} ber-IPK {angka(t0['IPK aktual'])} diprediksi {angka(t0['prediksi RF'])} "
    f"(meleset {angka(abs(t0['error RF (aktual - prediksi)']))} poin). Model tidak punya informasi yang membedakan mahasiswa ini, "
    "karena IPK lebih banyak dipengaruhi hal yang tidak ditanyakan di survei, seperti jam belajar, kehadiran, atau kemampuan awal. "
    "<b>Kesimpulannya, preferensi VARK tidak cukup untuk memprediksi IPK.</b> Ini temuan dari data, bukan kegagalan pipeline."))

# ---------- 5. Aplikasi & reproducibility ----------
isi.append(p("5. Aplikasi Streamlit dan reproducibility", "h1"))
isi += poin([
    "Satu aplikasi (<i>streamlit/app.py</i>) dengan dua tab. <b>Klasifikasi VARK</b> menampilkan kategori, nama framework, "
    "dan penjelasan kategori. <b>Regresi IPK</b> menampilkan IPK numerik, disclaimer bahwa angka ini bukan IPK resmi, "
    "dan peringatan jika prediksi di luar 0-4.",
    "Input berupa 16 pertanyaan VARK (boleh memilih lebih dari satu opsi) tanpa identitas. Jawaban dikodekan dengan fungsi "
    "<i>encode_vark</i> yang sama dengan notebook, dan prediksi berasal dari <i>Model_klasifikasi.joblib</i> dan "
    "<i>Model_regresi.joblib</i> yang dimuat ulang (pipeline lengkap, tanpa training ulang).",
    "Kedua notebook dapat di-Run All dari pembacaan dataset sampai penyimpanan model. Versi library dipin di "
    "<i>requirements.txt</i> (Python 3.12, scikit-learn 1.9.1). Petunjuk menjalankan ada di README.md.",
])

# ---------- 6. Keterbatasan ----------
isi.append(p("6. Keterbatasan", "h1"))
isi += poin([
    f"Data kecil ({card_a['data']['n_test']} responden test untuk klasifikasi, {card_b['data']['n_test']} untuk regresi), "
    "sehingga angka test bisa bergeser beberapa poin hanya karena kebetulan.",
    f"SVM terpilih mencapai macro-F1 1,00 di data train, sedangkan CV berulang (5-fold × 10) di data train memberi sekitar "
    f"{angka(ANGKA_NOTEBOOK['rcv_svm_f1'])}. Model cenderung menghafal data train, dan skor CV tunggal "
    f"{angka(a_cv.loc['SVM (tuning)', 'macro-F1 CV'], 3)} sedikit optimis. Eksplorasi tambahan di data train menunjukkan SVM tanpa "
    "StandardScaler (fitur sudah 0/1) dan Random Forest dengan max_features kecil bisa mengurangi gejala ini (sekitar +0,03 "
    "macro-F1). Ini kami catat sebagai pengembangan berikutnya.",
    "Label VARK dihitung dari jawaban yang sama dengan fitur. Model klasifikasi pada dasarnya meniru aturan skoring, "
    "bukan membuktikan bahwa gaya belajar tertentu ada atau lebih unggul. Kategori Seri adalah aturan operasional tugas.",
    "Hubungan VARK-IPK bersifat korelasional dan sangat lemah. Sampel bersifat sukarela (non-probabilitas), "
    "sehingga hasil belum tentu berlaku untuk seluruh mahasiswa.",
])

# ---------- 7. Kontribusi ----------
isi.append(p("7. Kontribusi anggota", "h1"))
baris_kontribusi = [["Anggota", "NPM", "Kontribusi"]]
for nama, npm in anggota:
    kunci = nama.split()[0]
    baris_kontribusi.append([nama, npm, tugas.get(kunci, "-")])
isi.append(tabel(baris_kontribusi, [LEBAR * 0.33, LEBAR * 0.15, LEBAR * 0.52]))

# ----------------------------------------------------------------------------------------------
# Tulis PDF
# ----------------------------------------------------------------------------------------------
def satukan_judul(daftar):
    """Gabungkan setiap judul (h1/h2) dengan elemen sesudahnya agar judul tidak tertinggal sendirian di bawah halaman."""
    hasil, tampung = [], []
    for f in daftar:
        tampung.append(f)
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            continue
        hasil.append(KeepTogether(tampung) if len(tampung) > 1 else tampung[0])
        tampung = []
    return hasil + tampung


isi = satukan_judul(isi)
FILE_PDF.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(FILE_PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Laporan UAS Pembelajaran Mesin - KelpAdam", author="Kelompok KelpAdam")
doc.build(isi, onFirstPage=nomor_halaman, onLaterPages=nomor_halaman)
for f in FILE_SEMENTARA:
    f.unlink(missing_ok=True)
print(f"Laporan tersimpan: {FILE_PDF}  ({doc.page} halaman)")
