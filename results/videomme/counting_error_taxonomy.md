# Video-MME Counting Baseline Error Taxonomy

Scope: baseline `Qwen/Qwen3-VL-8B-Instruct`, Video-MME `Counting Problem`, short + medium.

This is a text-based first-pass taxonomy. It is meant for diagnosis and sampling, not as a final human label.

## Overall

- Examples: 220
- Correct: 84
- Accuracy: 38.18%

## By Type

| Type | Total | Correct | Wrong | Acc | Main issue |
| --- | ---: | ---: | ---: | ---: | --- |
| object_count | 77 | 32 | 45 | 41.56% | static object quantity in one frame or whole clip |
| unique_identity_count | 18 | 7 | 11 | 38.89% | deduplicate identities across time |
| event_count | 47 | 17 | 30 | 36.17% | count event occurrences over time |
| repetition_count | 3 | 0 | 3 | 0.00% | count repeated action cycles |
| attribute_constrained_count | 63 | 23 | 40 | 36.51% | count with color/position/person/temporal constraints |
| comparative_count | 7 | 2 | 5 | 28.57% | compare counts among categories/options |
| other_count | 5 | 3 | 2 | 60.00% | unclear from text |

## By Duration And Type

| Duration/Type | Total | Correct | Wrong | Acc |
| --- | ---: | ---: | ---: | ---: |
| medium/attribute_constrained_count | 24 | 7 | 17 | 29.17% |
| medium/comparative_count | 4 | 1 | 3 | 25.00% |
| medium/event_count | 22 | 8 | 14 | 36.36% |
| medium/object_count | 38 | 16 | 22 | 42.11% |
| medium/other_count | 3 | 2 | 1 | 66.67% |
| medium/repetition_count | 2 | 0 | 2 | 0.00% |
| medium/unique_identity_count | 2 | 0 | 2 | 0.00% |
| short/attribute_constrained_count | 39 | 16 | 23 | 41.03% |
| short/comparative_count | 3 | 1 | 2 | 33.33% |
| short/event_count | 25 | 9 | 16 | 36.00% |
| short/object_count | 39 | 16 | 23 | 41.03% |
| short/other_count | 2 | 1 | 1 | 50.00% |
| short/repetition_count | 1 | 0 | 1 | 0.00% |
| short/unique_identity_count | 16 | 7 | 9 | 43.75% |

## Wrong Case Examples

### object_count

- `018-2` (short, Knowledge / Literature & Art): How many kinds of chords are played in the video? Answer=B, Pred=D. Options: A. Eight. / B. Seven. / C. Fourteen. / D. Six.
- `043-2` (short, Knowledge / Astronomy): How many people are watching TV in the video? Answer=C, Pred=A. Options: A. 1. / B. 3. / C. 2. / D. 4.
- `051-1` (short, Knowledge / Geography): How many bridges can be spotted in the video? Answer=B, Pred=D. Options: A. Three. / B. Four. / C. Five. / D. One.
- `052-2` (short, Knowledge / Geography): How many climbers are there in the video? Answer=A, Pred=B. Options: A. Five. / B. Four. / C. One. / D. Ten.
- `115-3` (short, Film & Television / Documentary): How many streams did the cat cross in the video? Answer=A, Pred=B. Options: A. 2. / B. 1. / C. 3. / D. 4.
- `117-3` (short, Film & Television / Documentary): How many giant petrels are seen in the video? Answer=D, Pred=A. Options: A. 2. / B. 4. / C. 3. / D. 1.
- `118-1` (short, Film & Television / Documentary): How many sand cats that can be observed in the video? Answer=C, Pred=B. Options: A. 1. / B. 2. / C. 3. / D. 4.
- `138-2` (short, Sports Competition / Esports): How many craches occurs in this video? Answer=B, Pred=A. Options: A. 1. / B. 2. / C. 3. / D. 4.

### unique_identity_count

- `008-2` (short, Knowledge / Humanity & History): How many different guitar-shaped instruments are there in the video? Answer=B, Pred=C. Options: A. 2. / B. 7. / C. 3. / D. 11.
- `028-3` (short, Knowledge / Biology & Medicine): How many different people appear in the video? Answer=C, Pred=D. Options: A. 3. / B. 4. / C. 1. / D. 2.
- `063-1` (short, Knowledge / Law): How many individuals are visible in the introductory shot of the video? Answer=A, Pred=D. Options: A. 5. / B. 6. / C. 7. / D. 4.
- `065-3` (short, Knowledge / Law): How many people can be seen holding cameras in the video? Answer=A, Pred=D. Options: A. 2. / B. 3. / C. 4. / D. 1.
- `105-3` (short, Film & Television / Movie & TV Show): How many individuals are present in the room? Answer=D, Pred=C. Options: A. 8. / B. 9. / C. 7. / D. 6.
- `130-1` (short, Film & Television / News Report): According to the information presented in the video, what was the exact number of individuals present in the store at the time? Answer=D, Pred=C. Options: A. 3. / B. 4. / C. 5. / D. 6.
- `136-1` (short, Sports Competition / Esports): According to the video, how many persons are shot to death by the player before he is dead? Answer=A, Pred=B. Options: A. 7. / B. 6. / C. 8. / D. 5.
- `207-3` (short, Artistic Performance / Variety Show): How many individuals depicted in the video are wearing glasses? Answer=C, Pred=D. Options: A. 0. / B. 2. / C. 3. / D. 1.

### event_count

- `003-1` (short, Knowledge / Humanity & History): How many national flags appear in the video? Answer=B, Pred=C. Options: A. 3. / B. 4. / C. 2. / D. 5.
- `042-1` (short, Knowledge / Astronomy): How many bodies are created after the collision? Answer=B, Pred=A. Options: A. 2. / B. 3. / C. 1. / D. 4.
- `077-2` (short, Knowledge / Life Tip): How many cups appear in this video? Answer=D, Pred=B. Options: A. 2. / B. 3. / C. 4. / D. 5.
- `083-3` (short, Knowledge / Technology): How many changes in the development of mobile phones are introduced in the video? Answer=B, Pred=D. Options: A. 4. / B. 6. / C. 3. / D. 5.
- `091-2` (short, Film & Television / Animation): How many times does the butterfly occur in this video? Answer=B, Pred=A. Options: A. 3. / B. 4. / C. 5. / D. 6.
- `123-3` (short, Film & Television / News Report): How many times does the interviewed girl appear in the video? Answer=C, Pred=D. Options: A. 4. / B. 1. / C. 2. / D. 3.
- `137-3` (short, Sports Competition / Esports): How many shots does the player take in the video? Answer=C, Pred=B. Options: A. 4. / B. 3. / C. 5. / D. 6.
- `157-3` (short, Sports Competition / Football): How many goals can be seen in the video? Answer=A, Pred=B. Options: A. 0. / B. 1. / C. 2. / D. 3.

### repetition_count

- `074-1` (short, Knowledge / Life Tip): How many steps does the man walk in this video? Answer=C, Pred=B. Options: A. 2. / B. 3. / C. 4. / D. 5.
- `544-1` (medium, Life Record / Fashion): When the motorcycle in the video leaves, how many people come out of the door? Answer=A, Pred=D. Options: A. 5. / B. 7. / C. 9. / D. 3.
- `565-2` (medium, Life Record / Travel): How many attractions are shown in the video? Answer=B, Pred=D. Options: A. 9. / B. 10. / C. 11. / D. 8.

### attribute_constrained_count

- `032-3` (short, Knowledge / Finance & Commerce): How many laptops are produced in the company factory in the video animation? Answer=A, Pred=B. Options: A. 9. / B. 6. / C. 8. / D. 7.
- `041-2` (short, Knowledge / Astronomy): How many times is the sun visible in the video? Answer=B, Pred=C. Options: A. 2. / B. 4. / C. 3. / D. 1.
- `055-1` (short, Knowledge / Geography): How many circles can be observed in the first few seconds of the video? Answer=B, Pred=D. Options: A. Four. / B. Five. / C. Nine. / D. Six.
- `061-1` (short, Knowledge / Law): How many red flags appear in the video? Answer=B, Pred=D. Options: A. 7. / B. 6. / C. 8. / D. 5.
- `084-3` (short, Knowledge / Technology): At the end of the video, how many books can be seen resting on the living room table? Answer=B, Pred=C. Options: A. 2. / B. 4. / C. 1. / D. 3.
- `099-1` (short, Film & Television / Animation): How many Spider-Men are visible in the video? Answer=B, Pred=C. Options: A. 2. / B. 3. / C. 4. / D. 5.
- `111-1` (short, Film & Television / Documentary): How many polar bears are visible/seen in the video? Answer=B, Pred=A. Options: A. 4. / B. 3. / C. 1. / D. 2.
- `113-2` (short, Film & Television / Documentary): In the second half of the video, the man held up several spheres with both hands. How many spheres did he hold up in total during this time? Answer=B, Pred=C. Options: A. 7. / B. 9. / C. 6. / D. 8.

### comparative_count

- `001-1` (short, Knowledge / Humanity & History): When demonstrating the Germany modern Christmas tree is initially decorated with apples, candles and berries, which kind of the decoration has the largest number? Answer=C, Pred=A. Options: A. Apples. / B. Candles. / C. Berries. / D. The three kinds are of the same number.
- `070-2` (short, Knowledge / Law): Which of the following options correctly states the number of people visible in the video? Answer=B, Pred=D. Options: A. 5. / B. 4. / C. 6. / D. 3.
- `348-3` (medium, Knowledge / Astronomy): At least how many total solar eclipses occurred between 1921 and 1970 according to the video? Answer=D, Pred=A. Options: A. 7 total solar eclipses. / B. 6 total solar eclipses. / C. 5 total solar eclipses. / D. 4 total solar eclipses.
- `449-3` (medium, Sports Competition / Basketball): Who gets the most points in the video? Answer=D, Pred=B. Options: A. Challenger in Gray. / B. Daffy. / C. Challenger in Black. / D. Bugs.
- `450-2` (medium, Sports Competition / Basketball): Who hit more threes in Game 1? Answer=C, Pred=B. Options: A. Players in white. / B. Players in black. / C. Same. / D. Cannot be inferred from the video.

### other_count

- `140-2` (short, Sports Competition / Esports): What is the pattern on the car? Answer=A, Pred=B. Options: A. A hand. / B. Lines. / C. A man. / D. An animal.
- `440-3` (medium, Sports Competition / Esports): What style is the video? Answer=A, Pred=D. Options: A. Funny clip. / B. Tutorial. / C. Vlog. / D. Match video.

