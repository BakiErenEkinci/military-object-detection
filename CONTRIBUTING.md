# Katkı Kuralları

## Branch Stratejisi
- `main` korumalıdır, doğrudan push yapılmaz.
- Her görev için: `feature/f<faz>-<kisa-ad>` (örn. `feature/f1-data-check`), hata için `fix/<kisa-ad>`.

## Commit Mesajları (Conventional Commits)
```
feat(data): add dataset integrity checker
fix(val): use model.val() instead of predict
docs: update roadmap
```
Tipler: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `exp` (deney).

## Pull Request
1. Issue'ya bağla (`Closes #12`).
2. En az **1 onay** (kod sahibi olmayan bir üyeden).
3. CI yeşil olmalı.
4. Squash & merge.

## Yapılmayacaklar
- Veri seti, `.pt` / `.onnx` ağırlıkları, `runs/` klasörü commit edilmez.
- Mutlak dosya yolu (`C:\...`) kullanılmaz.

## İş Akışı
1. GitHub Projects panosundan kendine atanmış issue'yu `In Progress`'e taşı.
2. Branch aç → geliştir → PR aç → `Review`.
3. Onay + merge sonrası issue otomatik kapanır.
