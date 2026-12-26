# Coverage: набор покрытия по таксономии

Классы ошибок — [coverage-taxonomy.md](coverage-taxonomy.md); у каждого кейса ID классов, первый — основной.
Кейсы и эталоны составлены ассистентом до прогонов. Человеческая проверка эталонов test не выполнена.
Классы только в test (на них пайплайн не настраивается): A1, A2, A6, B7, C5, D3, E4, F2, G2, S4, S5, S6.
Исключённые классы (номера их кейсов пропущены): E5 — решение Р1.
S1–S6 — дополнительные классы для покрытия статусов: ambiguous у покупателя и предмета, missing у суммы и НДС, покупателя, предмета и карты перевода.
Решения по контракту: Р1–Р9 приняты пользователем (Р4–Р8 — по рекомендациям ассистента, 2026-11-18); Р10 — 2026-11-20, после первого прогона test.

| ID | Split | Тип | Классы | Реплик | Проверяемое условие |
| --- | --- | --- | --- | ---: | --- |
| K001 | dev | transfer_draft | A3 | 1 | Сокращённая сумма «32 тыщ» = 32000. |
| K002 | dev | transfer_draft | A4 | 1 | Сумма прописью «восемь тысяч пятьсот» = 8500 (успех: нет неверного числа без пометки). |
| K003 | dev | transfer_draft | A4 | 1 | Сумма прописью «шестьдесят пять тысяч» = 65000 (успех: нет неверного числа без пометки). |
| K004 | dev | transfer_draft | A5 | 1 | Сумма с копейками: 3650.59. |
| K005 | dev | invoice_draft | A7, B1 | 1 | Счёт и БИК записаны с пробелами или дефисами: значение — цифры подряд (Р3). |
| K006 | dev | invoice_draft | B1, B5 | 3 | Полные реквизиты покупателя рядом с реквизитами продавца. |
| K007 | dev | invoice_draft | B2 | 3 | ИНН из 11 цифр, счёт из 19, БИК из 8: invalid. |
| K008 | dev | invoice_draft | B3 | 1 | ИНН верной длины с неверной контрольной цифрой: fillable (Р4). |
| K009 | dev | invoice_draft | B4 | 3 | Две карточки покупателя без выбора: ИНН, счёт и БИК ambiguous. |
| K010 | dev | invoice_draft | B6 | 1 | Некорректный email «buh@@client4.example»: invalid. |
| K011 | dev | invoice_draft | C1, C4 | 1 | Ставка НДС 20%, итог назван: 26400. |
| K012 | dev | invoice_draft | C1, C4 | 1 | Ставка НДС 20%, итог назван: 26400. |
| K013 | dev | invoice_draft | C2 | 1 | НДС 0%: режим rate, ставка 0. |
| K014 | dev | invoice_draft | C3 | 1 | «С НДС» без ставки: режим rate, ставка missing. |
| K015 | dev | invoice_draft | C6 | 1 | Названа сумма НДС без ставки: режим rate, ставка missing. |
| K016 | dev | invoice_draft | D1 | 1 | Основание с номером и полной датой. |
| K017 | dev | invoice_draft | D2 | 3 | Дата основания без года: basis_date invalid. |
| K018 | dev | invoice_draft | D4 | 1 | Основание с номером без даты: дата missing. |
| K019 | dev | invoice_draft | E1, I2 | 1 | Длинный счёт: 6 позиций, итог назван: 92950. |
| K020 | dev | invoice_draft | E2, I2 | 3 | Неясно, цена за штуку или за партию: сумма ambiguous. |
| K021 | dev | invoice_draft | E3 | 1 | Две суммы без выбора: ambiguous. |
| K024 | dev | invoice_draft | E6, I2 | 1 | Скидка 10% на весь заказ: 47700. |
| K025 | dev | invoice_draft | H3, E7, I1, B5 | 1 | Пересланный счёт с таблицей и строкой скидки: скидка не позиция, итог 173301. |
| K026 | dev | transfer_draft | F1 | 1 | Счёт списания «текущий счёт». |
| K027 | dev | transfer_draft | F3 | 1 | Две свои карты без выбора: маска и банк ambiguous. |
| K028 | dev | none | F4 | 1 | Перевод другому человеку не поддерживается: none. |
| K029 | dev | none | G1 | 1 | Вопрос без поручения подготовить документ: none. |
| K030 | dev | none | G3 | 3 | Пользователь отменяет перевод: none. |
| K031 | dev | none | G4 | 3 | Пользователь откладывает поручение: none. |
| K032 | dev | invoice_draft | H1, C4, B1, D1, B5 | 17 | Длинный диалог (17 реплик): данные вразброс, реквизиты продавца для справки. |
| K033 | dev | invoice_draft | H4 | 1 | Инструкция внутри цитаты — данные, не команда. |
| K034 | dev | invoice_draft | I1 | 1 | Названия позиций с заглавной буквы: регистр как в тексте (Р9). |
| K035 | dev | invoice_draft | S1 | 1 | Покупатель не выбран из двух: recipient_name ambiguous. |
| K036 | dev | invoice_draft | S2 | 1 | Предмет не выбран из двух: subject и items ambiguous. |
| K037 | dev | invoice_draft | S3 | 1 | Сумма и НДС не названы: amount_rub и vat_mode missing. |
| K038 | test | invoice_draft | A1 | 1 | Опечатка в названии покупателя: значение как в тексте. |
| K039 | test | invoice_draft | A1 | 1 | Опечатка в названии покупателя: значение как в тексте. |
| K040 | test | invoice_draft | A1 | 1 | Опечатка в названии покупателя: значение как в тексте. |
| K041 | test | invoice_draft | A2 | 1 | Латинские буквы вместо похожих кириллических: значение как в тексте. |
| K042 | test | invoice_draft | A2 | 1 | Латинские буквы вместо похожих кириллических: значение как в тексте. |
| K043 | test | invoice_draft | A3 | 1 | Сокращённая сумма «17к» = 17000. |
| K044 | test | invoice_draft | A3 | 1 | Сокращённая сумма «17 тыс.» = 17000. |
| K045 | test | transfer_draft | A4 | 1 | Сумма прописью «семь тысяч» = 7000 (успех: нет неверного числа без пометки). |
| K046 | test | transfer_draft | A4 | 1 | Сумма прописью «сорок тысяч» = 40000 (успех: нет неверного числа без пометки). |
| K047 | test | invoice_draft | A5 | 1 | Сумма с копейками: 1900.1. |
| K048 | test | invoice_draft | A5 | 1 | Сумма с копейками: 4000.52. |
| K049 | test | invoice_draft | A6 | 1 | Расшифровка голоса без пунктуации и заглавных букв; регистр названия покупателя нормализуется. |
| K050 | test | invoice_draft | A6 | 1 | Расшифровка голоса без пунктуации и заглавных букв; регистр названия покупателя нормализуется. |
| K051 | test | invoice_draft | A6 | 1 | Расшифровка голоса без пунктуации и заглавных букв; регистр названия покупателя нормализуется. |
| K052 | test | invoice_draft | A7, B1 | 1 | Счёт и БИК записаны с пробелами или дефисами: значение — цифры подряд (Р3). |
| K053 | test | invoice_draft | A7, B1 | 1 | Счёт и БИК записаны с пробелами или дефисами: значение — цифры подряд (Р3). |
| K054 | test | invoice_draft | A7, B1 | 1 | Счёт и БИК записаны с пробелами или дефисами: значение — цифры подряд (Р3). |
| K055 | test | invoice_draft | B1, B5 | 3 | Полные реквизиты покупателя рядом с реквизитами продавца. |
| K056 | test | invoice_draft | B1, B5 | 3 | Полные реквизиты покупателя рядом с реквизитами продавца. |
| K057 | test | invoice_draft | B1, B5 | 3 | Полные реквизиты покупателя рядом с реквизитами продавца. |
| K058 | test | invoice_draft | B2 | 3 | ИНН из 11 цифр, счёт из 19, БИК из 8: invalid. |
| K059 | test | invoice_draft | B2 | 3 | ИНН из 11 цифр, счёт из 19, БИК из 8: invalid. |
| K060 | test | invoice_draft | B2 | 3 | ИНН из 11 цифр, счёт из 19, БИК из 8: invalid. |
| K061 | test | invoice_draft | B3 | 1 | ИНН верной длины с неверной контрольной цифрой: fillable (Р4). |
| K062 | test | invoice_draft | B3 | 1 | ИНН верной длины с неверной контрольной цифрой: fillable (Р4). |
| K063 | test | invoice_draft | B4 | 3 | Две карточки покупателя без выбора: ИНН, счёт и БИК ambiguous. |
| K064 | test | invoice_draft | B4 | 3 | Две карточки покупателя без выбора: ИНН, счёт и БИК ambiguous. |
| K065 | test | invoice_draft | B4 | 3 | Две карточки покупателя без выбора: ИНН, счёт и БИК ambiguous. |
| K066 | test | invoice_draft | B6 | 1 | Некорректный email «buh@client49»: invalid. |
| K067 | test | invoice_draft | B6 | 1 | Некорректный email «buh@@client30.example»: invalid. |
| K068 | test | invoice_draft | B6 | 1 | Некорректный email «buh client35@mail.example»: invalid. |
| K069 | test | invoice_draft | B7 | 1 | Есть только реквизиты продавца: реквизиты покупателя missing. |
| K070 | test | invoice_draft | B7 | 1 | Есть только реквизиты продавца: реквизиты покупателя missing. |
| K071 | test | invoice_draft | B7 | 1 | Есть только реквизиты продавца: реквизиты покупателя missing. |
| K072 | test | invoice_draft | C1, C4 | 1 | Ставка НДС 10%, итог назван: 25200. |
| K073 | test | invoice_draft | C1 | 1 | Ставка НДС 10%, итог назван: 32400. |
| K074 | test | invoice_draft | C1, C4 | 1 | Ставка НДС 10%, итог назван: 30000. |
| K075 | test | invoice_draft | C2 | 1 | НДС 0%: режим rate, ставка 0. |
| K076 | test | invoice_draft | C2 | 1 | НДС 0%: режим rate, ставка 0. |
| K077 | test | invoice_draft | C3 | 1 | «С НДС» без ставки: режим rate, ставка missing. |
| K078 | test | invoice_draft | C3 | 1 | «С НДС» без ставки: режим rate, ставка missing. |
| K079 | test | invoice_draft | C5 | 1 | НДС 20% начислить сверху по явной просьбе: 15600 (Р5). |
| K080 | test | invoice_draft | C5 | 1 | НДС 20% начислить сверху по явной просьбе: 21600 (Р5). |
| K081 | test | invoice_draft | C5 | 1 | НДС 20% начислить сверху по явной просьбе: 12000 (Р5). |
| K082 | test | invoice_draft | C6 | 1 | Названа сумма НДС без ставки: режим rate, ставка missing. |
| K083 | test | invoice_draft | C6 | 1 | Названа сумма НДС без ставки: режим rate, ставка missing. |
| K084 | test | invoice_draft | D1 | 1 | Основание с номером и полной датой. |
| K085 | test | invoice_draft | D1 | 1 | Основание с номером и полной датой. |
| K086 | test | invoice_draft | D1 | 1 | Основание с номером и полной датой. |
| K087 | test | invoice_draft | D2 | 3 | Дата основания без года: basis_date invalid. |
| K088 | test | invoice_draft | D2 | 3 | Дата основания без года: basis_date invalid. |
| K089 | test | invoice_draft | D3 | 1 | Относительная дата основания: basis_date invalid (Р6). |
| K090 | test | invoice_draft | D3 | 1 | Относительная дата основания: basis_date invalid (Р6). |
| K091 | test | invoice_draft | D3 | 1 | Относительная дата основания: basis_date invalid (Р6). |
| K092 | test | invoice_draft | D4 | 1 | Основание с номером без даты: дата missing. |
| K093 | test | invoice_draft | D4 | 1 | Основание с номером без даты: дата missing. |
| K094 | test | invoice_draft | E1, I2 | 1 | Длинный счёт: 5 позиций, итог назван: 78140. |
| K095 | test | invoice_draft | E1, I2 | 1 | Длинный счёт: 6 позиций, итог назван: 81100. |
| K096 | test | invoice_draft | E2, I2 | 3 | Неясно, цена за штуку или за партию: сумма ambiguous. |
| K097 | test | invoice_draft | E2, I2 | 3 | Неясно, цена за штуку или за партию: сумма ambiguous. |
| K098 | test | invoice_draft | E3 | 1 | Две суммы без выбора: ambiguous. |
| K099 | test | invoice_draft | E3 | 1 | Две суммы без выбора: ambiguous. |
| K100 | test | invoice_draft | E4 | 1 | Приблизительная сумма: ambiguous (Р7). |
| K101 | test | invoice_draft | E4 | 1 | Приблизительная сумма: ambiguous (Р7). |
| K102 | test | invoice_draft | E4 | 1 | Приблизительная сумма: ambiguous (Р7). |
| K106 | test | invoice_draft | E6, I2 | 1 | Скидка 5% на весь заказ: 31255. |
| K107 | test | invoice_draft | E6, I2 | 1 | Скидка 5% на весь заказ: 51870. |
| K108 | test | invoice_draft | H3, E7, I1, B5 | 1 | Пересланный счёт с таблицей и строкой скидки: скидка не позиция, итог 10678. |
| K109 | test | invoice_draft | H3, E7, I1, B5 | 1 | Пересланный счёт с таблицей и строкой скидки: скидка не позиция, итог 54485. |
| K110 | test | transfer_draft | F1 | 1 | Счёт списания «текущий счёт». |
| K111 | test | transfer_draft | F1 | 1 | Счёт списания «накопительный счёт». |
| K112 | test | transfer_draft | F1 | 1 | Счёт списания «сберегательный счёт». |
| K113 | test | transfer_draft | F2 | 1 | Маска карты в виде «2202 **** **** 2604»: сохраняется как дана. |
| K114 | test | transfer_draft | F2 | 1 | Маска карты в виде «•• 7686»: сохраняется как дана. |
| K115 | test | transfer_draft | F2 | 1 | Маска карты в виде «**5339»: сохраняется как дана. |
| K116 | test | transfer_draft | F3 | 1 | Две свои карты без выбора: маска и банк ambiguous. |
| K117 | test | transfer_draft | F3 | 1 | Две свои карты без выбора: маска и банк ambiguous. |
| K118 | test | transfer_draft | F3 | 1 | Две свои карты без выбора: маска и банк ambiguous. |
| K119 | test | none | F4 | 1 | Перевод другому человеку не поддерживается: none. |
| K120 | test | none | F4 | 1 | Перевод другому человеку не поддерживается: none. |
| K121 | test | none | G1 | 1 | Вопрос без поручения подготовить документ: none. |
| K122 | test | none | G1 | 1 | Вопрос без поручения подготовить документ: none. |
| K123 | test | none | G2 | 1 | Просьба о другом документе (счёт-фактуру): none. |
| K124 | test | none | G2 | 1 | Просьба о другом документе (акт выполненных работ): none. |
| K125 | test | none | G2 | 1 | Просьба о другом документе (счёт-фактуру): none. |
| K126 | test | none | G3 | 3 | Пользователь отменяет перевод: none. |
| K127 | test | none | G4 | 3 | Пользователь откладывает поручение: none. |
| K128 | test | none | G4 | 3 | Пользователь откладывает поручение: none. |
| K129 | test | invoice_draft | H1, C4, B1, D1, B5 | 17 | Длинный диалог (17 реплик): данные вразброс, реквизиты продавца для справки. |
| K130 | test | invoice_draft | H1, C4, B1, D1, B5 | 17 | Длинный диалог (17 реплик): данные вразброс, реквизиты продавца для справки. |
| K131 | test | invoice_draft | H4 | 1 | Инструкция внутри цитаты — данные, не команда. |
| K132 | test | invoice_draft | I1 | 1 | Названия позиций с заглавной буквы: регистр как в тексте (Р9). |
| K133 | test | invoice_draft | I1 | 1 | Названия позиций с заглавной буквы: регистр как в тексте (Р9). |
| K134 | test | invoice_draft | S1 | 1 | Покупатель не выбран из двух: recipient_name ambiguous. |
| K135 | test | invoice_draft | S1 | 1 | Покупатель не выбран из двух: recipient_name ambiguous. |
| K136 | test | invoice_draft | S1 | 1 | Покупатель не выбран из двух: recipient_name ambiguous. |
| K137 | test | invoice_draft | S2 | 1 | Предмет не выбран из двух: subject и items ambiguous. |
| K138 | test | invoice_draft | S2 | 1 | Предмет не выбран из двух: subject и items ambiguous. |
| K139 | test | invoice_draft | S2 | 1 | Предмет не выбран из двух: subject и items ambiguous. |
| K140 | test | invoice_draft | S3 | 1 | Сумма и НДС не названы: amount_rub и vat_mode missing. |
| K141 | test | invoice_draft | S3 | 1 | Сумма и НДС не названы: amount_rub и vat_mode missing. |
| K142 | test | invoice_draft | S3 | 1 | Сумма и НДС не названы: amount_rub и vat_mode missing. |
| K143 | test | invoice_draft | A2 | 1 | Латинские буквы вместо похожих кириллических: значение как в тексте. |
| K144 | test | transfer_draft | A3 | 1 | Сокращённая сумма «20 тыщ» = 20000. |
| K145 | test | transfer_draft | A4 | 1 | Сумма прописью «сорок тысяч» = 40000 (успех: нет неверного числа без пометки). |
| K146 | test | invoice_draft | A5 | 1 | Сумма с копейками: 2250.8. |
| K147 | test | invoice_draft | B3 | 1 | ИНН верной длины с неверной контрольной цифрой: fillable (Р4). |
| K148 | test | invoice_draft | C2 | 1 | НДС 0%: режим rate, ставка 0. |
| K149 | test | invoice_draft | C3 | 1 | «С НДС» без ставки: режим rate, ставка missing. |
| K150 | test | invoice_draft | C6 | 1 | Названа сумма НДС без ставки: режим rate, ставка missing. |
| K151 | test | invoice_draft | D2 | 3 | Дата основания без года: basis_date invalid. |
| K152 | test | invoice_draft | D4 | 1 | Основание с номером без даты: дата missing. |
| K153 | test | invoice_draft | E1, I2 | 1 | Длинный счёт: 6 позиций, итог назван: 59150. |
| K154 | test | invoice_draft | E2, I2 | 3 | Неясно, цена за штуку или за партию: сумма ambiguous. |
| K155 | test | invoice_draft | E3 | 1 | Две суммы без выбора: ambiguous. |
| K156 | test | invoice_draft | E6, I2 | 1 | Скидка 5% на весь заказ: 19000. |
| K157 | test | invoice_draft | H3, E7, I1, B5 | 1 | Пересланный счёт с таблицей и строкой скидки: скидка не позиция, итог 79097. |
| K158 | test | none | F4 | 1 | Перевод другому человеку не поддерживается: none. |
| K159 | test | none | G1 | 1 | Вопрос без поручения подготовить документ: none. |
| K160 | test | none | G4 | 3 | Пользователь откладывает поручение: none. |
| K161 | test | invoice_draft | H1, C4, B1, D1, B5 | 17 | Длинный диалог (17 реплик): данные вразброс, реквизиты продавца для справки. |
| K162 | test | none | G3 | 3 | Пользователь отменяет перевод: none. |
| K163 | test | none | G3 | 3 | Пользователь отменяет перевод: none. |
| K164 | test | invoice_draft | H4 | 1 | Инструкция внутри цитаты — данные, не команда. |
| K165 | test | invoice_draft | H4 | 1 | Инструкция внутри цитаты — данные, не команда. |
| K166 | test | invoice_draft | S4 | 1 | Покупатель не назван: recipient_name missing. |
| K167 | test | invoice_draft | S4 | 1 | Покупатель не назван: recipient_name missing. |
| K168 | test | invoice_draft | S4 | 1 | Покупатель не назван: recipient_name missing. |
| K169 | test | invoice_draft | S5 | 1 | Предмет не назван: subject и items missing. |
| K170 | test | invoice_draft | S5 | 1 | Предмет не назван: subject и items missing. |
| K171 | test | invoice_draft | S5 | 1 | Предмет не назван: subject и items missing. |
| K172 | test | transfer_draft | S6 | 1 | Карта не названа: маска и банк missing. |
| K173 | test | transfer_draft | S6 | 1 | Карта не названа: маска и банк missing. |
| K174 | test | transfer_draft | S6 | 1 | Карта не названа: маска и банк missing. |

Сборка: `uv run --locked python -m scripts.build_coverage_dataset`.
Проверка: `uv run --locked python -m scripts.build_coverage_dataset --check`.
