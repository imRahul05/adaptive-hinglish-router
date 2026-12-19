"""Small hand-written word lists used as features (and by the keyword baseline).

Written from general knowledge of Hindi and Indian English, not from the test set.
Words that are common in both languages when romanised (to, is, main, me, the, do,
so, hi, par, us) are left out of the English list on purpose.
"""

HINDI_ROMAN = set("""
hai hain h hu hoon hun tha thi the ho hoga hogi honge hua hui hue raha rahi rahe
ka ki ke ko se mein mai me par pe tak liye wala wali wale waala
kya kyaa kyu kyun kyon kaise kaisa kaisi kab kahan kaha kaun kitna kitni kitne konsa kaunsa kaunsi
nahi nahin nhi na mat haan han ha ji accha acha achha theek thik bilkul
mera meri mere mujhe muje mujhko main mai hum hame hamein humko tum tumhe tumhara tumhari aap aapka aapki aapke
apna apni apne uska uski uske unka unki unke iska iski iske yeh ye yah woh wo vo vah inhe unhe
aur ya lekin par magar phir fir bhi to toh sirf bas abhi aaj kal parso subah shaam sham raat din dopahar
karo karna karni karne kar kiya kiye ki kijiye karein karenge karunga karungi kardo kar do de do dena dedo
dijiye do lo lena le liya diya dekho dekhna batao bata bataiye bataye bolo bol suno sun chalo chal jao jaana jana
aao aana aaya aayi aaye aega aayega aaegi milega milegi mila mili chahiye chaahiye chahta chahti sakta sakti sakte
paisa paise rupaye rupay rupee khana khaana paani pani ghar dukaan dukan gaadi gaadi sadak shahar gaon
bahut bohot bahot zyada jyada kam thoda thodi sab sabhi kuch koi kisi kaun jaldi der baad pehle pahle
yaar bhai bhaiya didi mummy mammi papa beta beti dost log
waqt samay kaam baat sawaal jawab madad pata dikhao bhejo bhej mangwa mangwao lagao lagana lag laga lagi
kyunki isliye agar jab tab jaise waise wahi yahi yahan wahan idhar udhar upar neeche andar bahar saath
""".split())

ENGLISH = set("""
a an the are was were am be been being have has had will would can could should shall may might must
i you he she we they it my your his her our their this that these those what when where why how which who
and or but because if then than with without from for of on in at by about into over under after before
not no yes please thanks thank sorry okay ok hello hey bye
want need get got give send show tell check book cancel change update pay paid order ordered deliver delivered
delivery refund return replace exchange track tracking status booking booked confirm confirmed reschedule
payment transfer balance account amount charge charged deducted failed fail pending issue problem complaint
call calling message number online offline app website login password otp link email
time today tomorrow yesterday morning evening night week month year minutes hours late early already still
again also just only very really too much many more less some any every all
help support customer service agent team manager boss meeting office interview job salary leave
plan recharge data network signal internet wifi speed slow fast
price cost cheap expensive offer discount coupon free total bill invoice receipt
appointment report test medicine tablet prescription
weather rain temperature hot cold
movie song music play pause stop next previous volume
flight seat window aisle platform pnr waiting cab ride driver location pickup drop airport
size color colour product item parcel package
exam result marks class teacher college course fees admission
please kindly urgent urgently actually basically seriously literally definitely
good bad great nice fine best worst new old wrong right correct
""".split()) - {"to", "is", "main", "me", "do", "so", "hi", "par", "us", "the"}
