r"""Hand-written word classes for the PSL sentence writer (sentences.py). DATA ONLY: no logic here.

Everything in this file was written by hand from a reading of the psl.org.pk word list and the HFAD sign
list. It encodes ordinary world knowledge (what is a food, a place, a person ...), NOT knowledge of PSL.

Notation inside the class strings (items separated by ";"):
    word            an internal key (sent_vocab.py): the dictionary norm_label, "label@category" for a
                    spelling with several meanings, or an HFAD key such as "bag", "i", "ka"
    word*5          sampling weight 5 (default 1): bigger = more common in the sentences
    ?word           a WISHED word: we believe there is no usable sign for it. Sentences that need it are not
                    written; they are counted, and the count ranks the word in the recording list.
A class can also be a dict {"cats": [...dictionary categories...], "minus": "...", "plus": "..."}:
every usable word of those categories except `minus`, plus the weighted items of `plus`.
"""
from __future__ import annotations

CLASSES: dict[str, object] = {
    # ------------------------------------------------------------------ people
    "FAMILY": """mother*9; father*9; brother*7; sister*7; friend female*7; papa*2; elder brother*2; elder sister*2;
        son*3; daughter*3; husband*2; wife*2; grandfather paternal*2; grandmother paternal*2; grandfather maternal;
        grandmother maternal; maternal grandfather; maternal grandmother; uncle chacha*2; uncle maamoo*2;
        aunt khala*2; aunt phuppi*2; cousin*2; best friend*2; neighbour*2; brother in law; father in law;
        daughter in law; brothers son; brothers daughter; sisters son; sisters daughter; brothers wife;
        grandson maternal; granddaughter maternal; grandson paternal; granddaughter paternal; brother in law sala;
        relative; teacher*5; doctor*2; tutor; coach; boss; ?classmate*3""",
    "FAMILY_PL": "parents*4; children*3; siblings; in laws; neighbors; colleagues; guests*2; ?grandparents",
    "PERSON_N": """boy*6; girl*6; man*4; woman*4; child*5; student*6; teacher*8; old man; old woman;
        youngster; doctor*3; principal*3; police officer*2; shopkeeper*2; farmer*2; nurse*2; guard; passenger;
        customer; patient; worker; servant; beggar; thief; orphan; neighbour; ?driver*3; ?person*2""",
    "PERSON_PL": "children*5; people*4; guests*2; parents*3; everybody*2; colleagues; audience; ?students*4; ?boys*2; ?girls*2",
    "PROF_COMMON": """teacher*8; doctor*8; engineer*5; nurse*4; farmer*4; police officer*4; pilot*4; soldier*4;
        shopkeeper*3; tailor*3; lawyer*3; scientist*3; artist*2; chef*2; dentist*2; mechanic*2; carpenter*2;
        electrician*2; plumber*2; painter house; journalist*2; judge*2; singer*2; actor actress; player*0;
        businessman businesswoman*2; accountant; banker; cashier; clerk; manager*2; professor*2; principal*2;
        surgeon; pharmacist; photographer; postman; barber*0; baker; butcher; cobbler; gardener; guard; janitor;
        laborer*2; librarian; secretary; waiter; writer*0; poet; musician; dancer; athlete; coach; interpreter*3;
        programmer; computer programmer; graphic designer; fashion designer; architect; reporter; firefighter;
        veterinarian; fisherman; student*6; worker*2; maid; servant; sweeper; bus driver*2; rickshaw driver;
        trader; technician; welder; mason; weaver; potter; jeweler; psychologist; sailor; politician;
        ?driver*4; ?writer*2; ?barber; ?player*2""",
    "PROF_ALL": {"cats": ["professions"], "minus": "printer@professions; rais; shah; sheikh; sultan",
                 "plus": """carpenter; police officer; police inspector; shepherd; foreman; roofer; structural engineer;
                 machinist; diagnostician; toxicologist; midwife; general practitioner; specialist; gynaecologist;
                 ent doctor; dressmaker; packer; admin officer; flight attendant; traffic controller; referee;
                 umpire; bowler; wicket keeper; boxer; camera operator; art director; sound engineer; magistrate;
                 jailer; chief justice; chief inspector; commander; sergeant; admiral; general; cowboy; apprentice;
                 mufti; qari; imam; chairman; security guard; owner; founder; landlord; optometrist; mediator;
                 senator; representative; employee; employer; client; consumer; ads manager; location manager;
                 social media manager; screen writer; comic artist; foley artist; storyboard artist;
                 wardrobe artist; script supervisor; fast bowler; spin bowler; lender; attendant"""},
    "BAD_PERSON": "thief*4; dacoit*2; criminal*2; gangster; robber*0; spy; kidnapper*0; hypocrite; bully; convict; inmate; fool; miser",
    "ROYAL": "king*3; queen*3; prince*2; princess*2; sultan; emperor; shah; nawab; president; prime minister; governor; minister government; mayor",

    # ------------------------------------------------------------------ places
    "PLACE_GO": """school*12; house*9; market*7; hospital*5; mosque*5; park@buildings-places*5; shop*4; office*4;
        bank*3; library*5; college*3; university*3; restaurant*3; hotel*2; zoo*3; museum*2; cinema*2;
        playground*5; classroom*4; clinic*2; pharmacy; post office*2; bus stop*2; train station; railway station;
        airport*2; village*3; city*2; garden*3; farm*2; beach*2; stadium*2; gymnasium; gym; bakery*2; book store;
        bookstore; cafe; cafeteria; school canteen*2; staffroom; barber shop; beauty salon; butcher shop;
        grocery store; supermarket; mall; shopping mall; medical store; police station; fire station; courthouse;
        factory*2; hostel*2; washroom*3; laboratory; auditorium; hall; swimming pool; gas station; bus station;
        art gallery; amusement park; jewellery store; shoe store; toy store; clothing store; tailor shop;
        stationery store; ice cream shop; coffee shop; candy shop; gift shop; general store; utility store;
        departmental store; department store; fast food restaurant; theater; dentist office; doctor office;
        doctors office; embassy; academy; institute; kindergarten; campus; study hall; reading room; computer room;
        community center; community centre; civic center; convention center; convention centre; dance studio;
        electronic store; farmers market; gallery; game store; hardware store; music shop; repair shop;
        sporting goods store; sports goods store; video store; camera store; appliance store; car dealership;
        car wash; chain store; boutique; fabric store; secondhand store; motel; natural history museum;
        public garden; office building; arcade; emporium; factory outlet; currency exchange; real estate agency;
        store; graveyard; shrine; fort; castle; orchard; dairy farm; greenhouse; circus; headquarters; barracks;
        prison; jail; city court; high court; supreme court; parliament; emergency room; operating room; icu;
        maternity ward; departure lounge; waiting area; terminal; gym; spa; hotel resort; lobby; studio system*0;
        godown; mill; power plant; water plant; training hall; audit room; assembly area; cricket field;
        football field; basketball court""",
    "ROOM": """kitchen*5; bedroom*4; bathroom*3; living room*3; dining room*2; classroom*4; washroom*2; basement;
        balcony; courtyard; garden*2; roof*2; hall; lounge; attic; computer room; hotel room; office*2; staffroom;
        library*2; laboratory; drying room; hallway; pantry; ?room*6""",
    "CITY": """karachi*6; lahore*6; islamabad*6; peshawar*3; quetta*3; multan*2; faisalabad*2; rawalpindi*2;
        hyderabad*2; sialkot; gujranwala; sargodha; sukkur; bahawalpur; larkana; mardan; mansehra; nowshera;
        nawabshah; mirpurkhas; thatta; dadu; jhang; sheikhupura; rohri; hala; murree*2; chakwal; sahiwal; gujarat;
        jhelum""",
    "PROVINCE": "punjab*3; sindh*3; balochistan*2; khyber pakhtunkhwa*2; gilgit baltistan; kashmir*2; azad kashmir",
    "COUNTRY": {"cats": ["countries-continents"],
                "minus": "north america; south america; africa; asia; europe; antarctica; west indies; tibet; turkey@birds",
                "plus": "pakistan*10; england*2; kuwait; america*3; china*3; india*2; saudi arabia*3; dubai*2; japan*2"},
    "CONTINENT": "asia*3; africa*2; europe*2; north america; south america; australia; antarctica",
    "LANDMARK": """badshahi mosque*3; minar e pakistan*3; shalimar gardens*2; lahore zoo*2; mazar e quaid*2;
        faisal mosque*2; mohenjo daro*2; data darbar; taj mahal; khyber pass; k2*2; chauburji; anarkali; alhamra;
        clifton; karachi port; quaid e azam library; karachi university; university of punjab; pakka qila;
        masoom shah minara; racecourse park; bolan pass; thar desert; indus river*2; arabian sea; himalayas;
        karakoram; siachen glacier; ravi river; chenab river; jehlum river; sutlej river; kabul river;
        allama iqbal airport; quaid e azam airport; port bin qasim; gulberg; model town; johar town; dha;
        hyderi town; karimabad; bahadurabad; gulshan e iqbal; charing cross; cloth market; kalma chowk; liberty;
        ghanta ghar; chandni saddar; makran coastal highway; karakoram highway; indus highway; super highway;
        n5 national highway; masjid e nabvi; baitullah; madina; mina; arafat; muzdalifah; bait ul muqaddas""",
    "NATURE_PLACE": """river*4; sea*4; mountain*4; jungle*3; desert*2; lake*3; beach*3; island*2; woods; hill*2;
        waterfall*2; canal*2; pond*2; cave; valley*0; coast; seashore; glacier; volcano; field*2; grassland;
        pasture; oasis; canyon; cliff; creek; stream; marsh; lagoon; harbor; port; delta; plateau; peninsula;
        iceberg; brook; cavern; coral reef; fjord; gully; ridge; riverbed; seabed; wetland; national park;
        mountain pass; mountain peak; mountain range; geyser; crater; cape; coastline""",

    # ------------------------------------------------------------------ school
    "CLASS_THING": """book*9; notebook*6; pen*7; pencil*7; eraser*3; sharpener*3; ruler*3; bag*6; school books*2;
        textbook*2; marker*2; blackboard*2; whiteboard*2; duster*2; chair*4; desk*4; calculator*2; dictionary*2;
        globe; chart paper; paper*3; stapler; file; folder; clipboard; notepad; inkpot; ink; ballpoint;
        ball point pen; tiffin carrier; tiffin*2; water bottle*2; timetable; school uniform*2; uniform; diary;
        hole punch; atlas; colored pencils*2; crayon; sketchbook; paintbrush; protractor; abacus; computer*3;
        laptop*2; projector; multimedia projector; bell; meter rod; binder; mechanical pencil; t square; lectern;
        lecturn; interactive board; chart; ?table*4; ?scissors*2; ?map*2; ?lunch box""",
    "SUBJECT": """math*7; english*7; urdu*7; science*6; islamiat*3; history*3; geography*3; physics*2; chemistry*2;
        biology*2; computer*3; pakistan studies*2; algebra; geometry; drawing*2; art*2; engineering; accounting;
        statistics; psychology; commerce; information technology; computer programming; graphic design;
        carpentry; braille; vocabulary; alphabet*2; sign language*3; multiplication table; multiplication;
        addition*2; subtraction*2; division; fraction; decimal; quraan*2; quran*2; hadith; robotics; agriculture;
        toxicology laboratory*0; astrology; audiology; neurology; dermatology; animation; photography*0;
        cinematography; video editing; data entry; first aid; ?music*2; ?grammar*2; ?spelling; ?lesson*4""",
    "LANGUAGE": "urdu*6; english*6; punjabi*3; sindhi*3; pushto*3; balochi*2; saraiki*2; sign language*4; international sign; ?arabic",
    "READABLE": """book*8; newspaper*5; story*5; magazine*2; novel*2; poem*3; letter*3; diary; textbook*2; quran*3;
        quraan; dictionary; message*2; e mail*2; report*2; sentence@grammar; paragraph*2; page*2; timetable;
        menu; recipe; biography; fable; riddle; blog; brochure; invitation; greeting card; cook book; hadith;
        news*2; script; summary; question*2; school books; word; idiom; quranic verse; surah; memo; invoice;
        prescription; syllabus; thesaurus; screenplay; agenda; checklist; guideline; ?lesson*4; ?chapter*2""",
    "WRITABLE": """letter*4; name*4; word*2; sentence@grammar*3; paragraph*2; poem*2; story*3; diary; e mail*2;
        report*2; summary; answer noun*3; address*2; application*2; message*2; date*2; alphabet; question*2;
        novel; blog; memo; cheque; prescription; number; essay*0; homework*4; assignment*2; biography; script;
        screenplay; checklist; riddle; ?essay*3; ?note*2""",
    "DRAWABLE": """drawing*2; cartoon*3; flower*4; tree*4; house*4; cat*2; fish*2; bird*2; sun*2; moon; star;
        mountain*2; triangle*2; square*2; rectangle; diagram*2; graph; landscape; portrait; cube; apple*2;
        butterfly*2; rainbow*2; flag*3; kite*2; car*2; boat; elephant; pyramid; cylinder; cone; sphere; oval;
        octagon; heart shape; parallelogram; semi circle; right angle; pie graph; angle; line; shape;
        political map; ?picture*4; ?circle*2; ?map*2""",
    "WATCHABLE": """tv television*6; movie*4; cartoon*4; drama*3; film movie; film; video*3; match game*4; news*3;
        documentary; fireworks; circus; concert; exhibition; cricket@sports-games*2; animation; feature film;
        video clip; thriller; episode; slide show; test cricket; one day cricket; twenty20; world cup; olympics;
        horse racing; car racing; kabaddi; hockey; football; magic""",

    # ------------------------------------------------------------------ things
    "DEVICE": """computer*6; laptop*4; mobile phone*7; telephone*2; tv television*3; camera*3; calculator*2;
        printer@computer*2; keyboard; mouse@computer; tablet computer; ipad; iphone; headphones; refrigerator*2;
        washing machine*2; microwave; microwave oven; fan*3; ceiling fan; air conditioner*2; electric iron*2;
        light bulb*2; generator; ups; watch*3; alarm clock; wall clock*2; sewing machine*2; projector; scanner;
        speaker; microphone; usb; flash drive; router; modem; battery; desktop computer; digital camera;
        video camera; camcorder; webcam; headset; earphone; monitor; lcd; led screen; computer screen; hard disk;
        external hard drive; cd; dvd; cd dvd player; mp3 player; ipod; macbook; joystick; video console;
        fax machine; copier; card reader; barcode reader; inkjet printer; desktop printer; color laser printer;
        color tv; cable tv; satellite dish; sound system; amplifier; receiver; intercom; cordless; blender;
        electric mixer; electric toaster; food processor; freezer; juice maker; rice cooker; sandwich maker;
        stand fan; wall fan; water cooler; water dispenser; water pump; hair dryer; electric razor; vacuum cleaner;
        dish washer; laminator; metal detector; calculator; telescope; microscope*2; binoculars; robot; machine*2;
        engine; alarm; ?radio*2; ?clock*3; ?charger*2; ?heater""",
    "VEHICLE": """car*6; bus*6; bicycle*5; motorcycle*5; rickshaw*4; train*4; airplane*3; taxi*2; van*2; truck*2;
        boat*2; ship*2; jeep; tractor*2; ambulance*2; cycle*2; helicopter*2; minibus; wagon; donkey cart; tricycle;
        subway; ferry; electric train; pick up truck; suzuki hi roof; limousine; fire truck; police car;
        delivery truck; oxcart; buggy; canoe; raft; sail boat; spaceship; rocket; submarine; cable car;
        hot air balloon; glider; bulldozer; crane; forklift; water tanker; oil tanker; trawler; minivan; jet;
        fighter jet; tank; armored vehicle; aircraft carrier; destroyer; stroller; wheelchair; trolley;
        shopping cart; hand trolley; luggage trolley; chair lift; elevator; escalator""",
    "RIDEABLE": "bicycle*6; motorcycle*5; horse*4; cycle*3; camel*2; donkey*2; tricycle; elephant; bus*3; train*2; rickshaw*2; swing*0",
    "CLOTHES": {"cats": ["clothes-accessories"],
                "minus": """fashion; cuff; collar; sleeve; clothes; mens wear; pamper; pampers; belt buckle; shoelace;
                wallet; purse; handbag; handkerchief; dress@verbs""",
                "plus": """shirt*6; shoe*6; shalwar kameez*5; cap*3; socks*3; sweater*4; coat*3; jeans*2; dupatta*3;
                kameez*2; shalwar*2; t shirt*3; hat*2; glasses*3; school uniform*4; uniform*2; frock*2; kurta*2;
                sandals; slippers*2; scarf*2; trousers*2; jeans pants; jacket*3; dress@clothes-accessories*2;
                hijab; belt; necktie; raincoat*2; watch*2; sunglasses; ring; necklace; bangles*2; earring; helmet*2;
                apron; life jacket; hard hat; goggles; safety glasses; swimsuit; bathrobe; dressing gown; turban;
                bow tie; party hat; nose pin; nose ring; pendant; wrist bracelet; ?gloves*2; ?boots; ?pants*2"""},
    "HOUSE_THING": """chair*4; desk*2; bed*4; sofa*3; cupboard*2; closet; shelf*2; mirror*3; lamp*2; carpet*2; rug;
        curtains*2; pillow*2; blanket*3; bedsheet; mattress; fan*3; door*5; gate*3; wall*3; roof*2; stairs*2; lock*2;
        key*4; bucket*2; towel*3; soap*4; shampoo*2; toothbrush*3; toothpaste*2; comb*2; tap*2; vase; cushion;
        wall clock*2; picture frame; drawers; crib; cot; bench*2; broom*2; mop; flower pot; candle*2; matchbox;
        umbrella*3; bottle*3; laundry basket; tissue box; tissue paper; toilet paper; ash tray; coffee table;
        furniture*2; tea set; aquarium; alarm clock; pillow case; comforter; rocking chair; king size bed;
        double bed; single bed; bathtub; wash basin; shower@bathroom; hand towel; hair brush; nail cutter; razor;
        mop bucket; scrub brush; air freshener; dettol; washing powder; laundry soap; hose pipe; flyswatter;
        ladder*2; rope*2; box cutter; candle; lantern; thermos; feeding bottle; toys*3; doll*2; balloon*2; ball*4;
        kite*2; gift*3; flag*2; photo*3; calendar*2; newspaper*2; garbage bag; dust pan; dusting cloth; sponge;
        suitcase*2; luggage; passport*2; ticket*3; wallet*2; purse*2; handbag; handkerchief; money*5; identity card*2;
        ?window*5; ?table*5; ?box*3; ?basket*2; ?plate*3; ?fork; ?picture*3; ?toy*2; ?clock*2""",
    "KITCHEN_TOOL": """spoon*4; knife*4; cup*5; glass@kitchen*5; bowl*3; pot*3; frying pan*2; kettle*2; jug*2;
        stove*3; oven*2; mug*2; tray*2; jar*2; teaspoon; tablespoon; pressure cooker*2; saucer; water glass;
        sauce pan; rolling pin; peeler; mortar and pestle; measuring spoon; measuring jug; measuring cup; whisk;
        plastic plate; dish*2; dish rack; grater; funnel; flour sieve; cutting board; container; bottle opener;
        butter knife; ladle; handi; wok; thermos; barbecue grill; barbeque grill; can; basin; cutlery; crockery;
        ?plate*5; ?fork*2""",
    "TOOL": """hammer*0; drill*2; electric drill; screw*2; wrench*2; pliers*2; ladder*2; shovel*2; rope*2; brush*2;
        glue*2; measuring tape*2; tool box*2; toolbox; tools*3; mallet; rasp; plane; sandpaper; scraper; trowel;
        clamp; crowbar; machete; jigsaw; circular saw; chainsaw; hand drill; cordless drill; drill press;
        back saw; coping saw; hole saw; chop saw; grooving saw; electric jigsaw; electric mitre saw; allen key;
        box wrench; glue gun; heat gun; caulking gun; air drill; air hose; jack; jackhammer; hand trolley;
        aluminium ladder; folding ladder; wooden ladder; laser measure; leaf blower; hay rake; scythe; plow;
        vice; anvil; bolt; nut@carpentry; latch; fuse; chalk line; level; philips screwdriver; squeegee;
        electric drill machine; jigsaw machine; planer; clippers; seam ripper; tracing wheel; thimble;
        pin; pin cushion; tailor chalk; needle*2; thread*2; tag gun; gsm cutter; spot removing gun;
        heat press machine; folding machine; fabric cutting machine; overlock machine; double needle machine;
        kansai machine; juki machine; sewing machine*2; lathe; vice machine; air blow gun; air die grinder;
        brass wire brush; chimney brush; centre punch; cropping tool; deluge gun; dipstick; inspection lamp;
        impact socket; deep socket; hoist; fire extinguisher*2; first aid box; surgical instruments;
        stethoscope; otoscope; microscope; magnet; pump; lever; filter; funnel; ?hammer*3; ?saw*2; ?scissors*3;
        ?screwdriver*2""",
    # ------------------------------------------------------------------ food
    "FRUIT": {"cats": ["fruits"], "minus": "fruits; fruit; sugar cane; raisin; tomato; orange@colors",
              "plus": """apple*5; banana*5; mango*6; orange@fruits*4; grape*3; watermelon*3; guava*2; pomegranate*2;
              strawberry*2; peach*2; pear; lemon*2; melon*2; pineapple; cherry; apricot*2; coconut; jamun;
              raspberry; walnut; almond*2; peanut*2; pista; fig"""},
    "VEG": {"cats": ["vegetables"], "minus": "vegetables; dry red chilli",
            "plus": """potato*5; onion*4; tomato*4; carrot*4; cucumber*3; spinach*3; cauliflower*2; cabbage*2; pea*2;
            radish*2; garlic*2; ginger*2; eggplant; pumpkin; turnip; corn*2; okra; mushroom; mint; coriander;
            green chilli"""},
    "DISH": """rice*7; roti*7; bread*6; egg*6; biryani*5; chicken*5; naan*3; paratha*4; samosa*4; burger*4; pizza*4;
        cake*4; chocolate*4; ice cream*4; biscuit*4; sandwich*3; salad*3; soup*3; fish*4; mutton*2; beef*2;
        chicken meat; goat meat; cow meat; lentils*2; lentil; daal chana; curry*3; pulao*2; korma; kabab*2; kebab;
        halwa puri*2; nihari; haleem; chapati*2; omelette*3; noodle; noodles*2; spaghetti; pasta; cheese*2;
        butter*3; honey*3; jam*2; yoghurt*2; yogurt*2; candy*2; toffee*2; sweets*4; chips*4; french fries*3;
        cookie*2; kheer*2; custard*2; jelly; pudding; jalebi*2; gulab jamun*2; barfi; rasmalai; kulfi*2; zarda;
        pakoray*3; chana chaat*2; fruit chaat*2; dahi baray; dahi bhally; popsicle; lollipop; cupcake;
        birthday cake; pastry*2; steak; snack*2; corn bread; boiled corn; roasted corn; seekh kabab;
        shami kabab; chicken tikka*2; rusk; puri; kulcha; roghni naan; vermicelli; sheer khorma*2; firni; rabri;
        shahi tukray; faluda; saag*2; sarsoo ka saag; paey; panjiri; mash daal; masoor ki daal; arhar daal;
        mong daal; sabut mong daal; channay ki daal; moong ki daal; sabut masoor; mince; syrup cake; icecream*2;
        kidney beans; chickpea; pasta; mayonnaise; sardine; poultry; veal; prawn; ?meat*5; ?food*8; ?daal*2""",
    "DRINK": """water*10; milk*7; tea*7; juice*5; lassi*3; cold drink*3; coffee*3; green tea*2; lemonade*2;
        milk shake*2; mineral water; sugar cane juice*2; kashmiri chai; rooh afza*2; sattu; pakola; coke; pepsi;
        sprite; 7 up; almond juice; bed tea; beverage; soup*2""",
    "MEAL": "breakfast*5; lunch*5; dinner*5",
    "SPICE": {"cats": ["spices"], "minus": "almond; pista; mint; coriander; ketchup",
              "plus": "salt*5; sugar*5; black pepper*2; red chilli*2; turmeric; cinnamon; vinegar; ketchup*2; flour*3; cooking oil*3; oil*2; honey; butter; garlic; ginger"},
    # ------------------------------------------------------------------ animals
    "PET": "cat*6; dog*6; rabbit*3; parrot*4; pigeon*3; fish*2; kitten*2; puppy*2; hen*3; goat*4; cow*4; horse*3; duck*2; sparrow; turtle; bunny; tortoise",
    "FARM_ANIMAL": "cow*5; goat*5; buffalo*4; sheep*3; hen*4; horse*3; donkey*3; camel*3; duck*2; chicken*2; mule; lamb; calf; goatling; turkey@birds; goose",
    "ZOO_ANIMAL": """lion*5; elephant*5; monkey*5; tiger*4; giraffe*3; zebra*3; bear*3; deer*3; camel*2; leopard*2;
        cheetah*2; peacock*3; parrot*2; crocodile*3; snake*3; hippopotamus; rhinoceros; kangaroo; panda*2; wolf*2;
        fox*2; ostrich; penguin; chimpanzee; orangutan; hyena; flamingo; eagle*2; owl*2; markhor*2; ibex;
        snow leopard; llama; porcupine; tortoise; turtle; alligator; cobra; swan; pelican; stork; falcon;
        vulture; walrus; antelope; mongoose; skunk; chipmunk; squirrel*2; dinosaur*2; bat""",
    "BIRD": """bird*6; sparrow*4; crow*4; parrot*4; pigeon*4; hen*3; duck*3; eagle*3; peacock*3; owl*2; koyal;
        cuckoo bird; woodpecker; vulture; swallow@birds; stork; seagull; quail; penguin; partridge; ostrich;
        goose; flamingo; dove*2; swan; falcon; pelican; heron; hummingbird; myna; turkey@birds""",
    "SEA_ANIMAL": "fish*8; shark*3; whale*3; dolphin*3; crab*2; octopus*2; turtle*2; jelly fish; prawn; lobster; seahorse; salmon; trout; carp; mahseer; herring; eel; swordfish; oyster; clam; snail; squid; sardine; frog*2; crocodile*2; duck*2; swan",
    "INSECT": """ant*4; bee*3; butterfly*4; mosquito*5; fly@insects-spiders-reptiles*4; cockroach*3; spider*3;
        honey bee*2; grasshopper; locust; dragonfly; moth; wasp; beetle; termite; flea; bed bug; lice;
        cricket@insects-spiders-reptiles; scorpion*2; earthworm; lizard*3; snake*3; frog*2; toad; rat*3;
        mouse@insects-spiders-reptiles*3; maggot; larva""",
    # ------------------------------------------------------------------ body and health
    "BODY_PART": """head*5; stomach*5; tooth*4; eye*4; ear*4; leg*4; hand*4; foot*4; back*4; throat*4; neck*3; knee*3;
        shoulder*3; arms*2; finger*3; nose*3; chest*2; ankle*2; elbow*2; thumb; toe; heel; hip; thigh; jaw; mouth*2;
        lip; face*2; skin*2; heart*2; spine; rib; palm; fist; forehead; cheek; chin; eyebrow; eyelid; knuckle;
        kidney; liver; lung; abdomen; muscle; bone*2; nail; hair*2; skull; tongue*0; ?arm*3; ?tongue""",
    "DISEASE": """fever*7; cough*5; headache*5; flu*4; toothache*3; sore throat*3; earache*2; allergy*3; diabetes*3;
        malaria*3; dengue fever*3; asthma*2; cancer*2; typhoid fever*2; diarrhea*2; chickenpox*2; measles*2;
        jaundice; hepatitis*2; tuberculosis; pneumonia; influenza; infection*2; migraine; blood pressure*3;
        hypertension; food poisoning*2; nausea; rash; sprain; fracture*2; bruise; blister; cholera; polio*2;
        rabies; tetanus; eczema; acne; arthritis; epilepsy; anaemia; bronchitis; constipation; dysentery;
        scabies; smallpox; leprosy; whooping cough; runny nose*2; dehydration; insomnia; obesity; depression;
        kidney stones; kidney stone; eye infection; eye allergy; heartburn; inflammation; stroke; tumor; cyst;
        aids; hiv; goiter; gangrene; meningitis; mental illness; paralysis; piles; peptic ulcers; angina;
        dental cavity; cavity; head lice; chest congestion; acute respiratory infection; lyme disease;
        athlete s foot; athlete s foot infection; sunburn; fungus; hemorrhage; brain hemorrhage; morning sickness;
        nearsightedness; farsightedness; nightblindness; blindness; deafness; autism; schizophrenia; seizure;
        syndrome; eye cataract; dry eyes prolonged computer use; chalazion lasts a few months painless;
        stye few days painfull; retinopathy; nephropathy kidney disease; pterygium grows on cornea;
        blepharitis dandruff on lashes; trichiasis misdirected lashes; symblepharon; photophobia light intolerance;
        obscure vision; lacrimation watering; corneal foreign body; weak bones; anorexia; impotency; infertility;
        malnourishment; virus@health-medical-care; ache*3; ?cold*4; ?stomachache*3; ?pain*5""",
    "MED_THING": """medicine*8; bandage*3; thermometer*3; syringe*2; vaccine*2; ointment*2; eye drops*2; ear drops;
        inhaler; aspirin; panadol*2; brufen; antibiotic*2; antibiotics; vitamin*2; first aid box*2; ice pack;
        wheelchair*2; crutches; stretcher; stethoscope; oxygen mask; nasal spray; prescription*2; heating pad;
        needle; syrup medicine*2; strepsils; joshanda; insulin; insulin injection; antiseptic; eye ointment;
        braces; plaster medical; pacemaker; iv drip; cofcol; coldene; elixir; sunscreen; face mask*0;
        dettol; ?injection*3; ?tablet*2; ?mask*2""",
    "MED_PROC": """xray*3; blood test*3; ultrasound*2; mri; surgery*3; operation*3; vaccination*3; eye test*2;
        eye operation; blood transfusion; chemotherapy; radiotherapy; physical therapy; speech therapy*2;
        occupational therapy; therapy; checkup*0; urine sample; blood sample; blood sugar test; pregnancy test;
        dental care; first aid*2; immunization; inoculation; angiography; plastic surgery; laser opertaion;
        caesarean section; caesarean; transplant; amputation; anesthesia; bed rest*2; treatment*3; examination@health-medical-care;
        diagnosis; audiogram; quarantine; isolation; kidney treatment; circumcorneal injection eye injection;
        massage; body massage; face massage; ?checkup*3""",
    # ------------------------------------------------------------------ play
    "SPORT": """cricket@sports-games*10; football*7; hockey*6; badminton*5; tennis*2; table tennis*2; basketball*2;
        volleyball*2; chess*2; ludo*4; cards*2; kabaddi*2; kabbadi; squash*2; baseball; rugby; golf; polo; snooker;
        billiards; hide and seek*4; hopscotch; marbles*2; gilli danda*2; pittu bari; kho kho; baraf pani;
        chum chum; snakes and ladders*2; monopoly; scrabble; checkers; bowling; ice hockey; computer game*3;
        arcade games; pinball; paintball; game*3; puzzle; jigsaw puzzlee; yo yo; ?carrom*2""",
    "SPORT_ACT": """swimming*4; karate*2; judo; boxing*2; gymnastics; archery; horse riding*2; kite flying*3;
        fishing*3; skipping rope*2; jump rope; weight lifting; aerobics; exercise*5; taekwondo; kung fu;
        martial arts; mountain climbing; sailing; rowing; diving; surfing; car racing; fencing; shooting;
        long jump; high jump; running jump; meditation; judo karate; scuba; jumping rope; painting*3; drawing*3;
        photography*0; pottery; quilting; wood carving; crochet; ?yoga; ?cooking*2; ?reading*2""",
    "INSTRUMENT": {"cats": ["music-dance"], "minus": "ballet; bhangra; organ music; whistle; recorder; rattle; chimes; organ",
                   "plus": "guitar*4; flute*3; tabla*3; sitar*2; harmonium*2; violin*2; trumpet; electric piano; grand piano; drums*0; ?piano*3; ?drum*2"},
    # ------------------------------------------------------------------ colours, numbers, time
    "COLOR": "black*4; blue*5; brown*2; green*5; grey*2; maroon; orange@colors*2; pink*3; purple*2; red*6; white*5; yellow*4; gold; silver; azure sky blue",
    "NUM_SMALL": "two*8; three*7; four@numbers*6; five*6; six@numbers*4; seven*3; eight*3; nine*2; 10*4",
    "NUM_BIG": "eleven; twelve*2; thirteen; fourteen; fifteen*2; sixteen; seventeen; eighteen; nineteen; 20*3; 30*2; 40; 50*2; 60; 70; 80; 90; 100*3; 500",
    "NUM_PRICE": "10*3; 20*3; 30; 40; 50*3; 60; 70; 80; 90; 100*4; 500*3; one thousand*2",
    "NUM_HOUR": "one*2; two*2; three*2; four@numbers*2; five*2; six@numbers*2; seven*3; eight*3; nine*2; 10*2; eleven; twelve*2",
    "ORDINAL": "first*5; third*3; fourth*3; fifth*4; sixth*3; seventh*2; eighth*2; ninth*2; tenth*3; ?second*4",
    "DAY": "monday*3; tuesday*2; wednesday*2; thursday*2; friday*4; saturday*3; sunday*5",
    "MONTH": "january*2; february; march@calendar-time*2; april; may; june*2; july; august*3; september; october; november; december*2",
    "SEASON": "summer*4; winter*4; spring*2; autumn*2; monsoon",
    "T_PAST": "yesterday*8; ?last night*2",
    "T_FUT": "tomorrow*8; day after tomorrow*2; next*0",
    "T_NOW": "today*8; now*4; right now*2; nowadays; tonight*2",
    "T_PART": "morning*6; evening*5; night*5; afternoon*3; noon*2",
    "T_FREQ": "always*4; sometimes*4; often*2; usually*2; regularly; occasionally; seldom; daily*4",
    "EVENT": """birthday*5; wedding*4; party*4; eid ul fitr*3; eid ul adha*3; independence day*3; festival*2; holiday*5;
        holidays*2; school holiday*2; examination@classroom*5; meeting*3; match game*3; competition*2; ramadan*3;
        ashura; muharram; iqbal day; defence day; labour day; eid e milad un nabi; shab e miraj; shab e qadar;
        chaand raat*2; valima; nikah; mayoon; baraat; milad; anniversary; funeral; seminar; interview*2;
        presentation*2; concert; exhibition*2; celebration*2; feast; election*2; procession; championship;
        marathon; race*2; olympics; world cup*2; special olympics; deaflympics; jubilee; banquet; audition;
        vaccination; operation; surgery; appointment*2; class*4; test cricket; summer*0; hajj*2; umrah;
        graduation*0; ?test*4; ?picnic*3; ?trip*2; ?lesson*2""",
    "WEATHER_ADJ": "hot*5; cold weather*5; pleasant*3; warm weather*2; calm weather; good*3; ?bad*3; ?cloudy*2; ?sunny*2",
    "WEATHER_N": """rain*6; storm*3; wind*3; snowing*2; smog*2; drizzle; hail; hail storm; hailstorm; thunder; lightning;
        dust storm; sand storm; sandstorm; flood*2; blizzard; breeze; shower@weather; tornado; heat; cold wave;
        monsoon; partly cloudy; earthquake*2; ?fog*2; ?snow*2""",
    # ------------------------------------------------------------------ adjectives
    "ADJ_FEEL": """happy*7; sad*6; tired*6; hungry*6; thirst*4; sick*5; ill*2; angry*5; worried*3; excited*3; bored*3;
        busy*4; ready*4; sorry*2; late*3; nervous*2; fearful*2; surprised*2; glad*2; proud*2; shy*2; lonely*2;
        confident; lucky*2; safe; exhausted; asleep; awake; anxious; ashamed; curious; depressed; dizzy;
        embarrassed; grateful; thankful; homesick; hopeless; impatient; jealous; joyful; cheerful; miserable;
        upset*2; unwell*2; unhappy*2; furious; grumpy; eager; alert; enthusiastic;
        heart broken; under pressure; free@adjectives*2; absent*3; present hazir*3; sure; unoccupied;
        ?afraid*3; ?well*2; ?scared*2""",
    "ADJ_TRAIT": """good*6; kind*4; intelligent*4; smart*3; lazy*4; brave*3; truthful*2; polite*3; rude*2; naughty*4;
        friendly*3; helpful*2; humorous; quiet*2; silly; stubborn; selfish; generous; gentle; careful*2; careless*2;
        cunning; wise*2; strong*4; weak*3; young*3; old*3; beautiful*3; rich*2; poor*2; famous*2; healthy*3; chubby;
        skinny; blind*2; hard of hearing*2; disabled; married; obedient*2; punctual*2; responsible*2; diligent;
        active*2; loving; caring; cute*2; crazy; mad; foolish; innocent*2; loyal; faithful; humble; arrogant;
        greedy; patient; successful*2; skillful; expert; fluent; affectionate; aggressive; agreeable; bold@adjectives;
        charming; childish; compassionate; considerate; courageous; daring; decent; dependent; energetic;
        fearless; fierce; graceful; gracious; harmless*0; impartial; independent; inquisitive; judgemental;
        kindhearted; knowledgeable; lively; merry; optimistic; overconfident; playful; rebellious; reckless;
        respectable; righteous; ruthless; selfless; sensitive; serious; shameless; short tempered; sincere;
        thoughtful; unfriendly; unkind; vicious; violent; brutal; absent minded; bilingual; blonde; easy going;
        elite; persistent; obnoxious; reluctant; willing; unwilling; worthy; youthful; senile; fit; illiterate;
        workshy; bald; devout; honest*0; ?tall*4; ?short*3; ?fat*2; ?thin*2; ?honest*3; ?clever*3; ?deaf*4; ?funny*2""",
    "ADJ_THING": """new*6; old*5; big*6; tiny*2; good*5; beautiful*3; cheap*3; expensive*4; heavy*3; broken*4;
        dirty*4; neat*3; tidy; wet*2; dry*2; useful*2; useless; special; different; strong*2; weak; hard; rough;
        smooth; sticky; shiny; colorful*2; delicate; durable; flat; hollow; huge*2; loose; tight; narrow; wide;
        straight; crooked; fashionable; fancy; gorgeous; luxurious; modern; ordinary; original; perfect; rare;
        simple; stylish; ugly*2; untidy; compact; brittle; duplicate; fake; transparent; spoiled; decorated;
        ?small*6; ?bad*4; ?clean*5; ?long*3; ?short*3; ?empty*2; ?full*2; ?soft*2; ?sharp""",
    "ADJ_FOOD": "delicious*7; fresh*4; hot*4; cold weather*2; sour taste*2; bitter taste*2; sour*2; healthy*2; good*4; cheap; expensive*2; ready*3; spoiled*2; ?sweet*4; ?tasty*3; ?spicy*3; ?salty",
    "ADJ_PLACE": "big*5; beautiful*5; near*4; far*5; new*3; old*3; neat*2; dirty*2; quiet*2; noisy*2; famous*3; safe*2; dangerous*2; nearby*2; huge; modern; peaceful; deserted; crowded*0; ?small*4; ?clean*4; ?closed*2; ?open*2",
    "ADJ_SUBJ": "easy*6; difficult*6; interesting*5; boring*3; necessary*4; useful*2; simple; enjoyable; ?hard; ?fun*2",
    "ADJ_ANIMAL": "big*5; tiny*2; dangerous*4; beautiful*3; fast@adjectives*4; slow*3; strong*3; cute*3; wild*3; hungry*2; huge*2; ferocious; fierce; gentle; lazy; smart; loyal; poisonous; ?small*4",
    "ADJ_EXCLUDE": """according; asteroids; nervous system; retina; absolute value; affection; authentication; long time;
        short time; second time; soon; old age; left side; right side; every; only; less; just; away; forward;
        inward; outward; upward; whole; entire; extra; double; hourly; monthly; annual; current@adjectives;
        previous; last; dear; fond; intent; keen; knowing; exceeding; individual; material; opposing; male; female;
        short term; available item; available time; crossed; touching; routine; whole hearted; half hearted;
        weak hearted; under pressure; stereo; binary; adhesive; alkaline; early; daily; recent; sudden""",
}

# ------------------------------------------------------------------------------------------ generic groups
# Words that only enter through generic frames. {"cats": [...]} = every usable word of the category that is
# not already in a class above and not in GENERIC_EXCLUDE.
GENERIC_OBJECT_CATS = ["construction", "textile", "carpentry", "automobile", "computer", "appliances", "kitchen",
                       "jewelry", "bathroom", "bedroom", "living-room", "around-the-house", "cleaning-products",
                       "hygiene", "beauty", "sewing", "arts", "airport", "beach", "media", "banking", "office",
                       "farming-agriculture", "hospitality", "military", "transport", "flowers-plants-trees",
                       "spices", "holidays-celebrations", "music-dance", "clothes-accessories", "food-general",
                       "food-dishes", "drinks", "sports-games", "weather", "space", "body-anatomy", "mammals",
                       "birds", "marine-life", "insects-spiders-reptiles", "health-medical-care", "classroom",
                       "buildings-places", "vocational"]
GENERIC_TOPIC_CATS = ["science", "mathematics", "geography", "grammar", "nouns-general", "government", "law-order",
                      "islamic-signs", "life-skills-training", "education", "death-funerals", "family-marriage",
                      "calendar-time", "numbers"]
GENERIC_PLACE_CATS = ["pakistan-places", "countries-continents"]

# Words kept out of the generic frames: verbs / adjectives filed in a noun category, road-sign phrases,
# and labels that are whole phrases. They are reported as "no sensible frame".
GENERIC_EXCLUDE = """bridge ahead; children crossing; cycle crossing; danger ahead; keep left; keep right;
    left turn ahead; right turn ahead; narrow road ahead; no u turn; no entry; no overtaking; no parking;
    slippery road; steep ascent; steep descent; stop ahead; wide road ahead; hump or rough road; be careful;
    work in progress; two way crossing; pedestrian crossing; no smoking; flight delayed; flight on time;
    may allah reward you; if allah wills; here i am; all praises to almighty allah; happy birthday;
    throw a party; gift wrap verb; bow verb; blow out; born; get breakfast; morning timing; oclock;
    have a good day; no ball; catch out; time out; timeout; lbw; over@sports-games; four@sports-games;
    six@sports-games; runs; first place; second place; third place; first position; second position;
    third position; greater than; less than; carry math; borrow number; obtain marks; number of dependents;
    construction of angle; set in order; drive for excellence; 6 s technique; cmt cut make and trim; snlm;
    upc; ppc depart; ie department; chain stitch 3n; self visit; operation in young age; so accentuator;
    so interjection; so in order to; sign language training for parents; on the job training; part time;
    left; right; top; bottom; center; middle; pronoun; prepositions; around the house; cleaning products;
    marine life; mammals; appliances; electronic appliances; buildings; a; pls savings account; ok;
    sms phone banking; internet banking or online banking; nic national identity card; fill; withdraw; lend;
    renew; ripe; fertile; reap; combine; dry out; quick drying; missing; misused; critical; prominent;
    transparent; unacceptable; uneven; uncut; unexcused; properly; perceive; sustain; subsidize; notify;
    super; viable; unique; technical; robotic; optional; industrious; precautionary; defective; cumulative;
    catalytic; experimental; excessive; corrosive; multifunction; hazardous; scarce; entitled; recommend;
    recruit; amplify; estranged; devoted; sisterly; brotherly; hereditary; inherit; nurture; wed; aged;
    extinct; inherited; atomic; electromagnetic; biological; renewable; varied; ultrasonic; subsonic;
    nonvascular; warm blooded; cold blooded; revolve; rotate; reduce; recycle; decay; antibacterial;
    temperate; tropical; melt; upwind; contagious; premature; physiological; intramuscular; intravenous;
    transdermal; disinfect; sterilize; vomit; sneeze; sick; ill; burn; legal; fake; kidnap; fine@law-order;
    private; engage; capture; defeat; defend; surrender; command; general; pierce; violate; depict;
    portray; reveal; decorate; decorative; sculpt; exfoliate; organic; amateur; maximum; fluff; bald;
    entertain; receive; digital; analog; virtual; online; offline; cordless; default; reset; reboot;
    download; upload; import; disconnect; rewind; record; tilt; bold@computer; italic; caps; standby;
    boot; fresh; sour; chop; cook; fry verb; measure; steam; neat; dusty; absent; primary; secondary;
    intermediate; fail; matriculate; study; edit; international; current@geography; pure; unlawful;
    devout; mortal; said; migrate; prostrate; missed; missed fast; missed salah; fast@islamic-signs;
    social; discriminate; islamic; expose show; sew; embroider; trim; hand stitched; knot; cut; chroma;
    circular; medium; mixed media; homage; hoax; pounce; quill; tone; undertone; form; media; hue; shade;
    template; composition; contrast; installation; critique; exhibit; realism; still life; op art;
    old master; perspective; next; again; later; after; always; future"""


# ------------------------------------------------------------------------------------------ English display
# English shown for a key when it is not the key itself (bracket words of the dictionary label removed).
EN = {
    "friend female": "friend", "papa": "father", "aunt khala": "aunt", "aunt phuppi": "aunt",
    "uncle chacha": "uncle", "uncle maamoo": "uncle", "grandfather paternal": "grandfather",
    "grandfather maternal": "grandfather", "grandmother paternal": "grandmother",
    "grandmother maternal": "grandmother", "maternal grandfather": "grandfather",
    "maternal grandmother": "grandmother", "brothers son": "nephew", "brothers daughter": "niece",
    "sisters son": "nephew", "sisters daughter": "niece", "brothers wife": "sister-in-law",
    "brother in law": "brother-in-law", "father in law": "father-in-law", "daughter in law": "daughter-in-law",
    "brother in law sala": "brother-in-law", "in laws": "in-laws", "neighbors": "neighbours",
    "granddaughter maternal": "granddaughter", "granddaughter paternal": "granddaughter",
    "grandson maternal": "grandson", "grandson paternal": "grandson",
    "tv television": "TV", "house": "home", "math": "maths", "english": "English", "urdu": "Urdu",
    "islamiat": "Islamiat", "pakistan studies": "Pakistan Studies", "punjabi": "Punjabi", "sindhi": "Sindhi",
    "pushto": "Pashto", "balochi": "Balochi", "saraiki": "Saraiki", "quran": "the Quran", "quraan": "the Quran",
    "hadith": "Hadith", "answer noun": "answer", "match game": "match", "film movie": "film",
    "play game": "play", "cold weather": "cold", "warm weather": "warm", "calm weather": "calm",
    "thirst": "thirsty", "present hazir": "present", "right correct": "right", "sour taste": "sour",
    "bitter taste": "bitter", "necessary": "important", "actor actress": "actor",
    "businessman businesswoman": "businessman", "painter house": "painter", "minister government": "minister",
    "jeans pants": "jeans", "icecream": "ice cream", "pakoray": "pakoras", "lentil": "lentils",
    "noodle": "noodles", "azure sky blue": "sky blue", "10": "ten", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy", "80": "eighty", "90": "ninety",
    "100": "one hundred", "500": "five hundred", "e mail": "email", "xray": "X-ray", "mri": "MRI scan",
    "icu": "ICU", "t shirt": "T-shirt", "7 up": "7 Up", "syrup medicine": "syrup", "plaster medical": "plaster",
    "kabbadi": "kabaddi", "jigsaw puzzlee": "jigsaw puzzle", "army unifrom": "army uniform",
    "barbeque grill": "barbecue grill", "lecturn": "lectern", "laser opertaion": "laser operation",
    "chiken meat": "chicken meat", "mosiac": "mosaic", "persperctive": "perspective", "erosin": "erosion",
    "chromosone": "chromosome", "exchane": "exchange", "appoinment": "appointment", "birhday hat": "birthday hat",
    "materbal cousin male": "cousin", "maternal cousin female": "cousin", "mamoozaad bhai": "cousin",
    "mamoozaad behen": "cousin", "chachazaad bhai": "cousin", "hiv": "HIV", "aids": "AIDS", "usb": "USB",
    "ups": "UPS", "lcd": "LCD", "cd": "CD", "dvd": "DVD", "k2": "K2", "dha": "DHA", "ent": "ENT",
    "sign language": "sign language", "who@health-medical-care": "the WHO", "salat": "prayer",
    "ache": "pain", "accounting": "accounting", "stars": "stars", "plants": "plants", "streets": "street",
    "solider": "soldier", "cheif": "chief", "untruth": "lie", "unoccupied": "free", "fast@adjectives": "fast",
    "free@adjectives": "free", "bold@adjectives": "bold", "athlete s foot": "athlete's foot",
    "athlete s foot infection": "athlete's foot", "dry eyes prolonged computer use": "dry eyes",
    "chalazion lasts a few months painless": "a chalazion", "stye few days painfull": "a stye",
    "nephropathy kidney disease": "kidney disease", "pterygium grows on cornea": "a pterygium",
    "blepharitis dandruff on lashes": "blepharitis", "trichiasis misdirected lashes": "trichiasis",
    "photophobia light intolerance": "photophobia", "lacrimation watering": "watering eyes",
    "circumcorneal injection eye injection": "eye injection", "dengue fever": "dengue fever",
    "day after tomorrow": "the day after tomorrow", "right now": "right now", "nowadays": "nowadays",
    "karachi": "Karachi", "lahore": "Lahore", "islamabad": "Islamabad", "peshawar": "Peshawar",
    "quetta": "Quetta", "multan": "Multan", "faisalabad": "Faisalabad", "rawalpindi": "Rawalpindi",
    "hyderabad": "Hyderabad", "pakistan": "Pakistan", "punjab": "Punjab", "sindh": "Sindh",
    "balochistan": "Balochistan", "khyber pakhtunkhwa": "Khyber Pakhtunkhwa", "kashmir": "Kashmir",
}

# keys shown with a capital first letter in English (proper names): every word of these classes
PROPER_CLASSES = ["CITY", "PROVINCE", "COUNTRY", "CONTINENT", "LANDMARK", "DAY", "MONTH", "LANGUAGE"]

# nouns that take no "a / an" and no plural "s"
MASS = set("""rice; roti; bread; biryani; chicken; naan; paratha; pizza; chocolate; ice cream; icecream; salad; soup;
    fish; mutton; beef; chicken meat; goat meat; cow meat; daal chana; curry; pulao; korma; halwa puri; nihari;
    haleem; chapati; spaghetti; pasta; cheese; butter; honey; jam; yoghurt; yogurt; candy; kheer; custard; jelly;
    pudding; jalebi; gulab jamun; barfi; rasmalai; kulfi; zarda; chana chaat; fruit chaat; dahi baray;
    dahi bhally; corn bread; boiled corn; roasted corn; chicken tikka; rusk; puri; kulcha; roghni naan;
    vermicelli; sheer khorma; firni; rabri; shahi tukray; faluda; saag; sarsoo ka saag; paey; panjiri; mash daal;
    masoor ki daal; arhar daal; mong daal; sabut mong daal; channay ki daal; moong ki daal; sabut masoor; mince;
    syrup cake; mayonnaise; poultry; veal; water; milk; tea; juice; lassi; coffee; green tea; lemonade;
    mineral water; sugar cane juice; kashmiri chai; rooh afza; sattu; pakola; coke; pepsi; sprite; 7 up;
    almond juice; bed tea; salt; sugar; flour; cooking oil; oil; turmeric; cinnamon; vinegar; ketchup;
    black pepper; red chilli; spinach; garlic; ginger; corn; okra; mint; coriander; paper; ink; money; luggage;
    furniture; soap; shampoo; toothpaste; toilet paper; tissue paper; washing powder; laundry soap; dettol;
    medicine; insulin; panadol; brufen; aspirin; joshanda; cofcol; coldene; strepsils; sunscreen; antiseptic;
    homework; news; tv television; cricket@sports-games; fireworks; glue; sandpaper; cutlery; crockery;
    rain; wind; smog; heat; thunder; lightning; snowing; hail; drizzle; fever; flu; diabetes; malaria;
    dengue fever; asthma; cancer; jaundice; hepatitis; tuberculosis; pneumonia; influenza; cholera; polio;
    rabies; tetanus; eczema; acne; arthritis; epilepsy; anaemia; bronchitis; constipation; dysentery; scabies;
    smallpox; leprosy; whooping cough; dehydration; insomnia; obesity; depression; nausea; diarrhea;
    chickenpox; measles; typhoid fever; food poisoning; blood pressure; hypertension; heartburn;
    inflammation; gangrene; meningitis; paralysis; piles; angina; chest congestion; sunburn; fungus;
    nearsightedness; farsightedness; nightblindness; blindness; deafness; autism; schizophrenia;
    retinopathy; blepharitis dandruff on lashes; trichiasis misdirected lashes; symblepharon;
    photophobia light intolerance; obscure vision; lacrimation watering; dry eyes prolonged computer use;
    nephropathy kidney disease; weak bones; anorexia; impotency; infertility; malnourishment; aids; hiv;
    head lice; athlete s foot; athlete s foot infection; kidney stones; peptic ulcers; mental illness;
    lyme disease; morning sickness; ache; surgery; chemotherapy; radiotherapy; physical therapy;
    speech therapy; occupational therapy; therapy; dental care; first aid; anesthesia; bed rest; treatment;
    quarantine; isolation; kidney treatment; plastic surgery; immunization; angiography; massage;
    body massage; face massage""".replace("\n", " ").split(";"))
MASS = {x.strip() for x in MASS if x.strip()}

# nouns that are already plural (no "a", verb agrees with "are")
PLURAL = {x.strip() for x in """parents; children; siblings; in laws; neighbors; colleagues; guests; people;
    everybody; audience; clothes; glasses; jeans; socks; shorts; sandals; slippers; trousers; jeans pants;
    pajamas; leggings; mittens; sunglasses; goggles; safety glasses; bangles; curtains; stairs; drawers; toys;
    tools; pliers; clippers; crutches; braces; lentils; noodles; noodle; sweets; chips; french fries; pakoray;
    kidney beans; eye drops; ear drops; antibiotics; school books; colored pencils; cards; marbles;
    snakes and ladders; arcade games; headphones; scissors; stars; plants; vegetables; fruits; crops;
    holidays; fireworks; surgical instruments; beans; arms""".replace("\n", " ").split(";") if x.strip()}

IRREGULAR_PLURAL = {
    "man": "men", "woman": "women", "child": "children", "foot": "feet", "tooth": "teeth", "mouse": "mice",
    "goose": "geese", "sheep": "sheep", "deer": "deer", "fish": "fish", "person": "people", "ox": "oxen",
    "leaf": "leaves", "knife": "knives", "wolf": "wolves", "calf": "calves", "shelf": "shelves",
    "scarf": "scarves", "thief": "thieves", "wife": "wives", "life": "lives", "loaf": "loaves",
    "potato": "potatoes", "tomato": "tomatoes", "mango": "mangoes", "buffalo": "buffaloes", "hero": "heroes",
    "mosquito": "mosquitoes", "old man": "old men", "old woman": "old women", "policeman": "policemen",
    "postman": "postmen", "fisherman": "fishermen", "businessman": "businessmen", "salmon": "salmon",
    "trout": "trout", "bus": "buses", "octopus": "octopuses", "hippopotamus": "hippopotamuses",
    "rhinoceros": "rhinoceroses", "cactus": "cacti", "sister-in-law": "sisters-in-law",
    "brother-in-law": "brothers-in-law", "father-in-law": "fathers-in-law",
    "daughter-in-law": "daughters-in-law", "jelly fish": "jellyfish", "squid": "squid", "carp": "carp",
    "herring": "herring", "mahseer": "mahseer", "swordfish": "swordfish", "markhor": "markhor",
    "ibex": "ibex", "police officer": "police officers", "tv television": "TVs",
}
