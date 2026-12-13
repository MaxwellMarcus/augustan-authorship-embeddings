# Synthetic short Latin poems

Sulpicia–synthetic cosine: 0.927107.

Our model sees only individual couplets, with no poem title, poem ID, line number, or total poem length. With equal-couplet averaging, regrouping these same 20 couplets as one 40-line poem produces exactly the same vector. Thus the number of lines per poem cannot directly cause a change through the encoder or this averaging formula. Real short poems may nevertheless have different language and structure, and a collection with fewer couplets has a noisier average. Equal-poem weighting adds a separate dependence on grouping because each normalized poem mean receives equal weight.

This is an exploratory synthetic control, not a test that isolates poem length. Topic, vocabulary, narrative voice, syntax, poetic quality, metre and AI generation all differ from the ancient poems. The generated poems use deliberately simple Latin and repeated constructions. They are not independent ancient-author samples. The draft targets elegiac couplets but is only approximate: 39 of 40 lines were accepted by CLTK’s scanner with supplied vowel lengths; one was not. Automatic acceptance is not independent proof of correct metre or idiom. Text was frozen before embedding; no poems were selected or revised because of their cosine scores. Exact line counts and total couplet count match Sulpicia; word counts are reported rather than forced to match.

See report.html for graphs, texts and exact data.

The generated average is farther from Sulpicia (0.9271) than the averages of Tibullus, Propertius or Ovid are (0.9785–0.9823). It is also closer to those three elegists (0.9578–0.9594) than to Sulpicia. Matching the six poem lengths therefore did not reproduce Sulpicia’s embedding pattern. This single synthetic corpus cannot determine how much of the original separation comes from length-related language, topic, style or sampling variation; averaging unrelated topics does not remove topic information.
