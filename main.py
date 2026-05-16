import cv2
import os
from ultralytics import YOLO

# 1. Load Model 
model = YOLO('models/best_v5.pt')
video_path = 'data/video_kandang_6.mp4'
cap = cv2.VideoCapture(video_path)

# --- SETUP PEREKAM VIDEO KE FOLDER OUTPUT ---
# Memastikan folder output ada agar tidak error
#os.makedirs('output', exist_ok=True)

# Ambil resolusi dan FPS dari video asli
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Buat alat perekam
output_path = 'output/hasil_deteksi_kandang_6.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
# --------------------------------------------

# --- DATABASE MEMORI ANTI-GLITCH ---
memori_jejak_id = {}
MIN_FRAME_TAMPIL = 6

print("==================================================")
print("Sistem Penghitung Ayam - Mode Anti ID-Switching")
print(f"Video hasil akan direkam ke: {output_path}")
print("Tekan 'q' pada keyboard untuk berhenti.")
print("==================================================\n")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 2. Menggunakan BoT-SORT dengan penyesuaian untuk Occlusion (Tumpang Tindih)
    results = model.track(frame, persist=True, conf=0.25, iou=0.6, tracker="botsort.yaml", verbose=False)

    ayam_di_layar = 0
    annotated_frame = frame.copy()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy()

        for box, t_id in zip(boxes, track_ids):
            ayam_di_layar += 1
            id_ayam = int(t_id)

            # 3. Catat kemunculan ID ini ke buku absen
            if id_ayam in memori_jejak_id:
                memori_jejak_id[id_ayam] += 1
            else:
                memori_jejak_id[id_ayam] = 1

            # 4. Visualisasi (Warna dibedakan: Merah jika belum sah, Hijau jika sah)
            x1, y1, x2, y2 = map(int, box)
            
            if memori_jejak_id[id_ayam] >= MIN_FRAME_TAMPIL:
                warna = (0, 255, 0) # Hijau = Sah
                status = f"ID: {id_ayam} (SAH)"
            else:
                warna = (0, 0, 255) # Merah = Masih Tahap Verifikasi
                status = f"ID: {id_ayam} (?)"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), warna, 2)
            cv2.putText(annotated_frame, status, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 2)

    # 5. Hitung ayam yang sudah SAH secara Live
    ayam_sah_live = sum(1 for jejak in memori_jejak_id.values() if jejak >= MIN_FRAME_TAMPIL)

    # 6. Dashboard Layar
    cv2.rectangle(annotated_frame, (10, 10), (450, 100), (0,0,0), -1)
    cv2.putText(annotated_frame, f"Ayam di Frame Ini: {ayam_di_layar}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Total Ayam SAH   : {ayam_sah_live}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # --- TAMPILKAN DAN REKAM ---
    cv2.imshow("Direct Counting - Anti Glitch", annotated_frame)
    out.write(annotated_frame) # Merekam layar

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release() # Mematikan perekam
cv2.destroyAllWindows()

# ==========================================
# FILTERING & LAPORAN AKHIR
# ==========================================
total_ayam_asli = sum(1 for jejak in memori_jejak_id.values() if jejak >= MIN_FRAME_TAMPIL)
total_id_dibuang = sum(1 for jejak in memori_jejak_id.values() if jejak < MIN_FRAME_TAMPIL)

print("\n==================================================")
print("LAPORAN AKHIR PENGHITUNGAN")
print("==================================================")
print(f"Total ID Tercipta  : {len(memori_jejak_id)} KTP")
print(f"ID Palsu Dibuang   : {total_id_dibuang} KTP (Halusinasi/Glitch)")
print("--------------------------------------------------")
print(f"TOTAL AYAM ASLI    : {total_ayam_asli} ekor")
print("==================================================\n")