# Hip-Hop AutoMix Pro (64-bit Float Python DSP + HTML Studio)

Trap, Drill, Jersey Club, R&B, Boom Bap ve Sexy Drill prodüktörleri için geliştirilmiş **64-bit float** iç işlem motoruna sahip otomatik stem mix & mastering yazılımı.

## Kurulum ve Çalıştırma (Yerel Sunucu)

1. Python 3.10+ ve `ffmpeg` (FLAC/MP3/AAC desteği için) kurulu olduğundan emin olun.
2. Bağımlılıkları yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
3. Sunucuyu başlatın:
   ```bash
   uvicorn app:app --reload --port 8000
   ```
4. Tarayıcıdan `http://127.0.0.1:8000` adresini açın.

## Özellik Özeti
- **64-bit Float Motor**: WAV (24-bit/32-bit/16-bit) ve FLAC dosyaları polyphase SRC ile 64-bit float'a dönüştürülür; büyük (50 MB+) stemler disk stream ile yüklenir.
- **Akıllı Analiz**: BPM, beat grid, swing, ton/key, bölüm tespiti (`intro`, `verse`, `hook`, `drop`, `bridge`, `outro`), rol sınıflandırma ve 808 pitch/glide kontrolü.
- **Kick–808 Kalbi**: Polarite testi (30–100 Hz max enerji), ms hizalama, 40–100 Hz multiband sidechain ve <120 Hz kesin mono.
- **Masking & Sahne**: Bark bantları maskeleme matrisi, dinamik demasking, bant bazlı genişlik haritası, all-pass decorrelation, goniometre ve güvenlik kapıları.
- **Master & Çıktı**: 4x oversampled `-1.0 dBTP` True-Peak limiter, `-14 LUFS` Streaming Master, `-8..-10 LUFS` Mastered Beat, `-6 dBFS` Vokal-Hazır Mix, 24-bit WAV / 16-bit noise-shaped dither WAV ve `-6 dBFS` headroom stem çıktıları.
