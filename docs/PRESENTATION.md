# Презентация: 2D Object Detection — сравнение SSDLite и Faster R-CNN  
# Presentation: 2D Object Detection — Comparing SSDLite and Faster R-CNN

Структура слайдов и **слова к ним** в двух языках. Каждый блок «Слайд» = один слайд.  
Slide structure and **speaker notes** in both languages. Each "Slide" block = one slide.

### Тайминг на ~10 минут / Timing for ~10 minutes

| Слайд | Ориентир (RU) | Approx. time (EN) |
|-------|----------------|-------------------|
| 1 Титул | ~30 с | ~30 s |
| 2 Цель | ~1 мин | ~1 min |
| 3 Модели | ~1 мин | ~1 min |
| 4 Данные | ~1 мин | ~1 min |
| 5 Результаты | **~1,5 мин** | **~1.5 min** |
| 6 По классам | ~1 мин | ~1 min |
| 7 Доп. работа | ~1–1,5 мин | ~1–1.5 min |
| 8 Выводы | ~1 мин | ~1 min |
| 9 Спасибо | ~20 с | ~20 s |
| **Итого** | **~8–9 мин** | **~8–9 min** |

Текущего текста хватает на **около 8–9 минут**. Чтобы уверенно заполнить **10 минут**: (1) покажите на слайде 5 таблицу и кратко прокомментируйте каждую строчку; (2) на слайде 6 или 7 добавьте **одну картинку** из `results/qualitative` (4 панели) и 1–2 предложениями разберите, что видно; (3) на слайде 3 можно добавить 1–2 фразы про якоря (SSD) и RPN (Faster R-CNN). Либо оставьте 8–9 мин доклада и 1–2 мин на вопросы.

*The current script is enough for about **8–9 minutes**. To comfortably fill **10 minutes**: (1) show the results table on slide 5 and briefly comment each row; (2) add **one figure** from `results/qualitative` on slide 6 or 7 and describe what’s visible in 1–2 sentences; (3) on slide 3 add a sentence on anchors (SSD) and RPN (Faster R-CNN). Or keep 8–9 min and leave 1–2 min for Q&A.*

**Проверка синхронизации слайд ↔ слова:** Слайды 1–9 и слова к ним согласованы. Дополнено: (2) Goals — в словах явно CPU vs MPS; (3) Models — озвучены «якоря», «RPN / RoI head»; (5) Main results — числа 8 vs 32 мин и сноска про preprocess/NMS; (8) Conclusions — числа 68.2% vs 49.2%. Остальное уже совпадало.

---

## Слайд 1 / Slide 1: Титульный / Title

**RU — На слайде:**
- Заголовок: «2D Object Detection: сравнение SSDLite320 и Faster R-CNN на Pascal VOC»
- Подзаголовок: курс / предмет, ФИО, дата

**EN — On slide:**
- Title: «2D Object Detection: Comparing SSDLite320 and Faster R-CNN on Pascal VOC»
- Subtitle: course / subject, name, date

**RU — Слова:**  
«Добрый день. Тема доклада — сравнение двух детекторов объектов: одностадийного SSDLite320 и двухстадийного Faster R-CNN с бэкбоном MobileNetV3-Large на наборе Pascal VOC.»

**EN — Speaker notes:**  
«Good afternoon. Today I'll compare two torchvision object detectors: the one-stage SSDLite320 and the two-stage Faster R-CNN, both based on MobileNetV3, on the Pascal VOC benchmark.»

---

## Слайд 2 / Slide 2: Цель работы / Goals

*Короткий, концептуальный: цель и оси сравнения. Детали протокола — на слайде «Data and protocol».*

**RU — Что вставить на слайд:**

**Заголовок:**  
Goals (что и зачем)

**Буллеты (4 пункта):**
- **Вопрос:** Какой лёгкий детектор лучше при разных ограничениях (точность vs скорость vs размер модели)?
- **Scope:** Детекторы torchvision на Pascal VOC; дополнительно стресс-тест на смену домена (COCO).
- **Оси сравнения:** точность (mAP@0.5), рабочая точка (F1), латентность/FPS (CPU vs MPS), размер FP32.
- **Итог:** практическая рекомендация для сценариев «качество важнее» vs «развёртывание важнее».

---

**EN — What to put on the slide:**

**Title:**  
Goals (what and why)

**Bullets (4 items):**
- **Question:** Which lightweight detector is better under different constraints (accuracy vs speed vs model size)?
- **Scope:** torchvision detectors on Pascal VOC; additional COCO domain-shift stress test.
- **Axes compared:** accuracy (mAP@0.5), operating point (F1), latency/FPS (CPU vs MPS), FP32 footprint.
- **Outcome:** practical recommendation for quality-first vs deployment-first settings.

---

**RU — Слова:**  
«Цель — понять, какой лёгкий детектор лучше в каких условиях: когда важнее точность, когда скорость или размер. Сравниваем детекторы torchvision на VOC и дополнительно на подмножестве COCO. Смотрим по осям: mAP, F1 в рабочей точке, латентность и размер модели — в том числе сравниваем CPU и MPS. В итоге даём практическую рекомендацию: когда выбирать качество, когда — удобство развёртывания.»

**EN — Speaker notes:**  
«The goal is practical: to understand which lightweight detector to choose under different constraints—accuracy, speed, or model size. We compare two torchvision detectors on VOC and add a COCO domain-shift stress test. We report mAP, operating-point F1, latency on CPU vs MPS, and FP32 footprint. The outcome is a clear recommendation: when to choose quality-first and when deployment constraints matter more.»

---

## Слайд 3 / Slide 3: Модели (кратко) / Models (overview)

**RU — Что вставить на слайд (скопировать в PowerPoint/Google Slides):**

Заголовок слайда: **Модели**

Два столбца или два блока текста:

| **SSDLite320** | **Faster R-CNN** |
|----------------|------------------|
| Один проход по изображению | Два этапа: RPN + RoI head |
| Якоря (anchors), одна сеть | Сначала регионы, потом классификация |
| Встроенный ресайз (torchvision): 320×320 | Встроенный ресайз (torchvision): min side ≈ 800, max ≈ 1333 |
| Быстрый инференс | Выше точность |

**EN — What to put on the slide (copy into PowerPoint/Google Slides):**

Slide title: **Models**

Two columns or two text blocks:

| **SSDLite320** | **Faster R-CNN** |
|----------------|------------------|
| Single pass over image | Two stages: RPN + RoI head |
| Anchors, one network | Propose regions, then classify |
| Internal resize (torchvision): 320×320 | Internal resize (torchvision): min side ≈ 800, max ≈ 1333 |
| Fast inference | Higher accuracy |

**RU — Слова (озвучить, не писать на слайд):**  
«SSDLite — одностадийный детектор: одна сеть, якоря, сразу выдаёт боксы и классы. Faster R-CNN — двухстадийный: сначала RPN предлагает кандидатов, затем RoI head уточняет и классифицирует. Важно: в torchvision у моделей разные встроенные правила ресайза. У SSDLite это фиксированные 320×320, а у Faster R-CNN — ресайз по минимальной стороне (примерно 800 px, с ограничением по максимальной). Это влияет на интерпретацию скорости и экспериментов с разрешением.»

**EN — Speaker notes (say aloud, not on slide):**  
«SSDLite is a one-stage detector: it predicts boxes and classes in a single pass using dense anchors. Faster R-CNN is two-stage: an RPN proposes candidate regions and an RoI head refines and classifies them. One practical detail: in torchvision the models use different internal resize policies. SSDLite resizes to a fixed 320×320, while Faster R-CNN resizes by min side (around 800 px, with a max cap). This matters when interpreting latency and any resolution sweeps.»

---

## Слайд 4 / Slide 4: Данные и протокол / Data and protocol

*Как именно измеряем: детали протокола. Первый слайд (Goals) отвечает «зачем», этот — «как».*

**RU — На слайде (буллеты, компактно):**
- **Train:** VOC2007+2012 trainval (fine-tuning)
- **Test:** VOC2007 test (N=4,952; 20 классов)
- **Eval:** VOC07 11-pt mAP@0.5, IoU=0.5; «difficult» не учитываются
- **Operating point:** P/R/F1 при score_thr=0.3 (Macro, Micro)
- **Stress test:** подмножество COCO val2017 (N=1000, seed=42), только VOC-классы

**EN — On slide (bullets, compact):**
- **Train:** VOC2007+2012 trainval (fine-tuning)
- **Test:** VOC2007 test (N=4,952; 20 classes)
- **Eval:** VOC07 11-pt mAP@0.5, IoU=0.5; “difficult” ignored
- **Operating point:** P/R/F1 at score_thr=0.3 (Macro, Micro)
- **Stress test:** COCO val2017 subset (N=1000, seed=42), VOC classes only

**RU — Слова:**  
«Детали протокола: обучение на trainval VOC 07+12, финальная оценка на тесте VOC2007 — почти 5 тысяч изображений, 20 классов. mAP считаем по стандарту VOC07, 11-point, IoU 0.5, сложные объекты не учитываем. В рабочей точке приводим P, R и F1 при пороге 0.3 — макро и микро. Плюс стресс-тест на тысяче изображений из COCO с теми же 20 классами.»

**EN — Speaker notes:**  
«Protocol details: train on VOC 07+12 trainval, final eval on VOC2007 test. mAP is VOC07 11-pt at IoU 0.5, difficult ignored. Operating point: P/R/F1 at score_thr=0.3, macro and micro. Stress test on 1000 COCO images, VOC classes only.»

---

## Слайд 5 / Slide 5: Основные результаты / Main results

**Источник данных:** `results/voc_native.txt` (вывод `python -m src.evaluate_voc_subset --root data --ckpt checkpoints/voc`).  
**Source:** `results/voc_native.txt` (output of the same command).

**RU — Левый блок (буллеты):**
- **Качество:** Faster R-CNN выше SSDLite на VOC2007 test по mAP@0.5 и F1.
- **Вычислительная стоимость:** Faster R-CNN медленнее в этом прогоне оценки (CPU).
- **Интерпретация:** mAP считается по ранжированным детекциям (без порога по score); F1 — в фиксированной рабочей точке (score_thr=0.3).

**RU — Таблица на слайде:**

| Метрика | SSDLite320 | Faster R-CNN |
|---------|------------|--------------|
| VOC07 mAP@0.5 | 49.2% | **68.2%** |
| Macro F1 @ score_thr=0.3 | 0.46 | **0.57** |
| VOC2007 test eval time (CPU) | ~8 min | ~32 min |

*Сноска (мелким или в speaker notes):* Время оценки зависит от устройства/бэкенда и включает препроцессинг и постобработку (NMS), как в скрипте оценки.

**EN — Left block (bullets):**
- **Quality:** Faster R-CNN > SSDLite on VOC2007 test (mAP@0.5 and F1).
- **Compute cost:** Faster R-CNN is slower in this evaluation run (CPU).
- **Interpretation:** mAP uses ranked detections (no score threshold); F1 is reported at a fixed operating point (score_thr=0.3).

**EN — Table on slide:**

| Metric | SSDLite320 | Faster R-CNN |
|--------|------------|--------------|
| VOC07 mAP@0.5 | 49.2% | **68.2%** |
| Macro F1 @ score_thr=0.3 | 0.46 | **0.57** |
| VOC2007 test eval time (CPU) | ~8 min | ~32 min |

*Footnote (small or in speaker notes):* Note: Eval time depends on device/backend and includes preprocessing + postprocessing (NMS) as implemented in the evaluation script.

**RU — Слова:**  
«По качеству Faster R-CNN обходит SSDLite по mAP и F1 на тесте VOC2007. По скорости в этом прогоне на CPU двухстадийная модель заметно медленнее — около 32 минут против 8. Напоминаю: mAP считается по всей ранжированной кривой без порога, а F1 — в одной рабочей точке, порог 0.3. Время в таблице включает препроцессинг и NMS, как в нашем скрипте оценки.»

**EN — Speaker notes:**  
«On VOC2007 test, Faster R-CNN clearly outperforms SSDLite on both mAP and F1. In this CPU evaluation run, Faster R-CNN is also noticeably slower—about 32 minutes versus 8 minutes. A quick reminder: mAP is computed over the full ranked list of detections (no fixed score threshold), while F1 is reported at one operating point, score threshold 0.3. The evaluation time includes preprocessing and NMS as implemented in our script.»

---

## Слайд 6 / Slide 6: По классам (примеры) / Per-class (examples)

**Подзаголовок слайда / Slide subtitle:**  
RU: AP по классам на VOC2007 (IoU=0.5): топ-5 и боттом-5 примеров  
EN: Per-class AP on VOC2007 (IoU=0.5): top-5 and bottom-5 examples

**RU — На слайде (буллеты):**
- Сильные классы (Faster R-CNN): cat, train, car (высокий AP).
- Сложные для обеих моделей: bottle, boat, pottedplant (низкий AP).
- Вывод: Faster R-CNN выше по большинству классов; паттерны сложности классов совпадают у обеих моделей.

**EN — On slide (bullets):**
- Per-class results show a consistent pattern: Faster R-CNN is higher across both the easiest and the hardest classes.
- Hard classes—like bottle or pottedplant—remain challenging for both models, but Faster R-CNN degrades less.
- Takeaway: the easy vs hard class pattern is similar for both models; the gap is mostly a uniform shift in AP.

**Что значит эта пометка**  
Если в буллетах написать «Faster R-CNN wins on **all 20** classes», преподаватель может спросить: «Где это видно?» Поэтому либо оставляем осторожную формулировку «**most** classes» (без доказательства), либо добавляем на слайд одно из двух: **мини-таблицу** с числами AP по классам (хотя бы топ-5 и боттом-5) или **одну строку** «ΔAP (Faster − SSD) > 0 для всех 20 классов» + маленькая таблица ΔAP. Ниже — готовые данные из `voc_native.txt`, которые можно вставить на слайд.

**Optional proof (если хотите утверждать “wins on all 20 classes”):**  
Добавьте на слайд один из вариантов ниже.

**Вариант A — одна строка + мини-таблица (топ-5 и боттом-5 по AP):**

Текст на слайд: *ΔAP (Faster R-CNN − SSDLite) > 0 for all 20 classes.*

| Class (top 5 by AP) | SSD AP | Faster AP | ΔAP |
|---------------------|--------|-----------|-----|
| cat                 | 0.69   | **0.83**  | +0.14 |
| dog                 | 0.61   | **0.81**  | +0.20 |
| train               | 0.69   | **0.78**  | +0.09 |
| car                 | 0.65   | **0.78**  | +0.14 |
| person              | 0.59   | **0.77**  | +0.17 |

| Class (bottom 5)    | SSD AP | Faster AP | ΔAP |
|---------------------|--------|-----------|-----|
| bottle              | 0.18   | **0.45**  | +0.27 |
| boat                | 0.28   | **0.57**  | +0.28 |
| pottedplant         | 0.22   | **0.36**  | +0.14 |
| chair               | 0.32   | **0.48**  | +0.16 |
| cow                 | 0.37   | **0.73**  | +0.36 |

Во всех 20 классах ΔAP > 0 (источник: `results/voc_native.txt`).

**Вариант B — только одна строка (без таблицы):**  
На слайд: «Faster R-CNN has higher AP than SSDLite for all 20 VOC classes (see voc_native.txt per-class AP).»  
Так можно, если не хотите загромождать слайд; при вопросе покажете файл или полную таблицу.

**RU — Слова:**  
«По классам сильнее всего выглядят cat, train, car у Faster R-CNN. Сложные для обеих — bottle, boat, pottedplant. В целом Faster R-CNN выше по большинству классов, при этом какие классы трудные — совпадает у обеих моделей.»

**EN — Speaker notes:**  
«Strong classes for Faster R-CNN are cat, train, car. Challenging for both are bottle, boat, potted plant. Overall Faster R-CNN is higher on most classes; class difficulty is consistent across models.»

---

## Слайд 7 / Slide 7: Что ещё сделано / Additional work

**RU — На слайде:**
- Бенчмарки: латентность (FPS), размер модели (параметры, МБ)
- Анализ чувствительности: разрешение, порог уверенности, IoU
- Качественная визуализация: **одна картинка = 4 панели в ряд:** исходное фото | разметка (GT) | SSDLite320 | Faster R-CNN

**EN — On slide:**
- Benchmarks: latency (FPS), model size (params, MB)
- Sensitivity analysis: resolution, score threshold, IoU
- Qualitative visualisation: **one figure = 4 panels in a row:** original | GT | SSDLite320 | Faster R-CNN

**RU — Слова:**  
«Помимо точности, замерялись скорость инференса и размер модели, проведён анализ чувствительности к разрешению и порогам. Качественные результаты — это не несколько моделей поверх одной картинки: берётся одно и то же фото и показывается в четырёх панелях — слева просто изображение, потом с разметкой ground truth, потом с предсказаниями SSDLite, справа с предсказаниями Faster R-CNN. Так наглядно сравниваются оба детектора на одних и тех же сценах.»

**EN — Speaker notes:**  
«Besides accuracy, we measured inference speed and model size and ran sensitivity analysis on resolution and thresholds. The qualitative figures use the same photo in four panels — original, ground truth, SSDLite, Faster R-CNN — to compare both detectors on the same scenes.»

---

### Где и как вставить картинки из results/qualitative

**Где вставлять**
- **Слайд 7 (What else done / Additional work)** — логичное место: там уже есть буллет «Qualitative visualisation». Добавьте **одну** картинку под буллетами (или рядом с текстом «one figure = 4 panels»).
- Либо **слайд 6 (Per-class)** — одна картинка как пример «как это выглядит по классам» (под буллетами или вместо части текста).

**Сколько картинок**
- На доклад достаточно **одной** картинки (один файл = одно фото в 4 панелях). Так слайд не перегружен и за 10 минут успеете показать.
- В приложении/backup можно иметь 2–3 штуки (например sample_005, sample_008, sample_010), но на слайде показывать одну.

**Как вставить (PowerPoint / Google Slides)**

1. Откройте слайд 7 (или 6).
2. **Вставка → Рисунок / Insert → Image** и выберите файл из папки проекта:  
   `Search/results/qualitative/sample_XXX.png` (например `sample_005.png` или `sample_008.png`).
3. Вставленное изображение растяните по ширине слайда или оставьте по центру, чтобы было видно все 4 панели (Image | GT | SSDLite | Faster R-CNN). При необходимости немного уменьшите высоту, чтобы влезли буллеты.
4. Подпись под картинкой (по желанию): *Example: VOC2007 test — original | GT | SSDLite320 | Faster R-CNN (score ≥ 0.3).*

**Путь к файлам (на вашем компьютере)**  
`/Users/valeriia_reznik/Search/results/qualitative/sample_001.png` … `sample_016.png` (или сколько сгенерировали). Выберите один с читаемыми боксами (например 005, 007, 008).

---

## Слайд 8 / Slide 8: Выводы / Conclusions

**RU — На слайде (буллеты):**
- **Точность:** Faster R-CNN стабильно выше на VOC2007 (mAP@0.5: 68.2% vs 49.2%) и при смене домена на COCO.
- **Эффективность:** SSDLite даёт лучший профиль по скорости на CPU и размеру (FP32), предпочтителен для развёртывания при ограниченных ресурсах.
- **Воспроизводимость:** фиксированное подмножество COCO (N=1000, seed=42), зафиксированные версии ПО, скриптовый пайплайн train/eval/bench (см. Appendix).

**EN — On slide (bullets):**
- If accuracy is the priority, Faster R-CNN is the better choice: 68.2% vs 49.2% mAP@0.5 on VOC2007, and it stays ahead under COCO domain shift.
- If CPU speed or model size is critical, SSDLite is a good fit: it's smaller in FP32 and faster in the reported CPU benchmark.
- Reproducibility: the COCO subset is fixed (N=1000, seed=42), software versions are logged, and train/eval/bench are scripted (Appendix).

**RU — Слова:**  
«По точности выигрывает Faster R-CNN: на VOC2007 это 68.2 против 49.2 процентов по mAP, и он же сильнее при переносе на COCO. По эффективности SSDLite предпочтительнее, когда важны скорость на CPU и размер модели. Воспроизводимость обеспечена фиксированным подмножеством COCO, версиями софта и скриптовым пайплайном — детали в приложении.»

**EN — Speaker notes:**  
«Accuracy: Faster R-CNN wins — 68.2% vs 49.2% mAP on VOC2007, and stronger under COCO shift. Efficiency: SSDLite is better for CPU speed and footprint when resources are limited. Reproducibility: fixed COCO subset, logged versions, scripted pipeline — see Appendix.»

---

## Слайд 9 / Slide 9: Вопросы / Спасибо — Q&A / Thank you

**RU — На слайде:**
- «Спасибо за внимание. Вопросы?»
- Контакты / ссылка на репозиторий (по желанию)

**EN — On slide:**
- «Thank you for your attention. Questions?»
- Contact / repository link (optional)

**RU — Слова:**  
«На этом я заканчиваю. Готов ответить на вопросы.»

**EN — Speaker notes:**  
«That’s all from my side. I’m happy to take questions.»

---

## Шпаргалка для ответов / Q&A cheat sheet

**1. Почему только VOC? / Why VOC only?**  
**RU:** Чтобы сравнить архитектуры в равных условиях без переноса с COCO; при необходимости можно добавить дообучение на COCO.  
**EN:** To compare architectures on equal footing without COCO transfer; fine-tuning on COCO can be added if needed.

**2. Почему 10 эпох? / Why 10 epochs?**  
**RU:** Баланс между временем обучения и сходимостью; можно повторить с большим числом эпох.  
**EN:** Trade-off between training time and convergence; the experiment can be repeated with more epochs.

**3. Что такое difficult? / What is “difficult”?**  
**RU:** В VOC часть объектов помечена как «сложные»; по стандарту они не учитываются в подсчёте TP/FP и в числе GT.  
**EN:** In VOC some objects are marked “difficult”; by standard they are excluded from TP/FP counts and from GT count.

**4. mAP vs F1?**  
**RU:** mAP учитывает всю кривую P–R; F1 при фиксированном пороге 0.3 показывает качество в одной рабочей точке.  
**EN:** mAP uses the full P–R curve; F1 at fixed threshold 0.3 reflects performance at one operating point.

---

## Как устроены картинки в results/qualitative / How the qualitative images work

**RU:**  
Скрипт `python -m src.visualize_voc_qualitative` для каждого выбранного фото из VOC 2007 test создаёт **один** PNG-файл (например, `sample_001.png`). В этом файле **одно и то же изображение** повторено **четыре раза в ряд** (четыре панели одинакового размера):

1. **Image** — исходное фото без рамок.  
2. **Ground Truth** — то же фото с нарисованными рамками и подписями классов из разметки VOC.  
3. **SSDLite320** — то же фото с предсказаниями первой модели (боксы и классы с score ≥ 0.3).  
4. **Faster R-CNN** — то же фото с предсказаниями второй модели (так же score ≥ 0.3).

То есть **не** «много моделей на одной картинке» (не наложение), а **одно фото в четырёх вариантах**: без рамок, с эталонной разметкой, с детекциями SSDLite, с детекциями Faster R-CNN. Так удобно сравнивать две модели на одних и тех же сценах. Количество таких картинок задаётся флагом `-n` (по умолчанию 8).

**EN:**  
The script `python -m src.visualize_voc_qualitative` produces **one** PNG per chosen VOC 2007 test image (e.g. `sample_001.png`). In that file the **same image** is repeated **four times in a row** (four panels, same size):

1. **Image** — original photo, no boxes.  
2. **Ground Truth** — same image with VOC annotation boxes and labels.  
3. **SSDLite320** — same image with the first model’s predictions (boxes and labels, score ≥ 0.3).  
4. **Faster R-CNN** — same image with the second model’s predictions (score ≥ 0.3).

So it is **not** “many models on one picture” (no overlay): it is **one photo in four variants** — no boxes, ground truth, SSDLite detections, Faster R-CNN detections. That makes it easy to compare the two models on the same scenes. The number of such figures is set by the `-n` flag (default 8).
