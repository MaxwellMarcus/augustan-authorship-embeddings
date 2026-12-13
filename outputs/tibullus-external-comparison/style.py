"""Fixed function-word representation inherited from the first experiment."""
FUNCTION_WORDS=set('''a ab abs ad ante apud circa circum contra cum de e ex extra in inter intra ob per post prae praeter pro propter sine sub super supra trans
et ac atque aut uel seu siue sed at ast autem tamen uerum nam namque enim etenim ergo igitur itaque nec neque non ne ni nisi si sin ut uti quam quomodo quia quoniam quod dum donec quando quamquam quamuis licet quippe
ego me mei mihi nos nobis noster nostra nostrum nostri nostrae nostris nostros nostras nostram nostro
tu te tui tibi uos uobis tuus tua tuum tui tuae tuis tuos tuas tuam tuo uester uestra uestrum
se sui sibi suus sua suum suae suis suos suas suam suo
meus mea meum meae meis meos meas meam meo
is ea id eius ei eum eam eo eorum earum eis eos eas ii iis
hic haec hoc huius huic hunc hanc hos has his horum harum hac
ille illa illud illius illi illum illam illo illos illas illis illae
iste ista istud istius isti istum istam isto istis istos istas
ipse ipsa ipsum ipsius ipsi ipsam ipso ipsos ipsas ipsis ipsae
idem eadem eundem eandem eodem eidem eiusdem iidem isdem
qui quae quod quis quid quem quam cuius cui quo qua quibus quos quas quorum quarum
quicumque quaecumque quodcumque quemcumque quocumque quacumque cuiuscumque quibuscumque
quisquam quicquam quidquam cuiquam quemquam quaquam quisque quaeque quodque quidque quemque cuique quoque
aliquis aliquid aliquem alicui aliquo aliqua nullus nulla nullum nulli nullo ullus ulla ullum ulli ullo
alter altera alterum alius alia aliud alii alios alias alio alterius alteri aliisque
sum es est sumus estis sunt eram eras erat erant ero eris erit erimus eritis erunt sim sis sit simus sitis sint esse fui fuit fuere fuerunt fuisse fuerat foret fuerit
an num utrum utrique uterque utrumque uter utriusque ambo
iam nunc tunc tum sic ita tam tantum adeo etiam quidem modo quoque semper saepe umquam numquam nondum adhuc rursus iterum usque adhinc hinc inde ibi illic hic ubi unde quare cur quotiens totiens
magis minus plus potius satis paene prope longe bene male uix fere forte forsan forsitan frustra haud immo
o ah a heu ei en ecce aeque mecum tecum secum nobiscum uobiscum utcumque quandocumque quascumque'''.split())
# Preserve productive -que, but do not split lexical endings or closed-class compounds.
QUE_EXCEPTIONS=FUNCTION_WORDS|set('ubique unique usque denique undique utrinque utroque utrimque quinque propinque relinque torque'.split())
NAME_FORMS=set('lygdamus lygdami sulpicia sulpiciae tibullus tibullo tibulle cerinthe cerintho neaera neaerae messalla messallae'.split())

def units(token):
    w=token['norm']
    if w.endswith('que') and len(w)>4 and w not in QUE_EXCEPTIONS:
        return [(w[:-3],w[:-3] in FUNCTION_WORDS),('que',True)]
    return [(w,w in FUNCTION_WORDS)]

