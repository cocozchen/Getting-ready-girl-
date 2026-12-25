"""
Recommendation engine that maps face features and selected style to makeup recommendations.

Focuses on makeup-relevant features: eye shape, lip type, skin tone, eyebrow shape, and face shape.
Provides specific, actionable tips tailored to each feature and style combination.
"""


def get_recommendations(face_attributes: dict, style: str) -> dict:
    """
    Generate makeup recommendations based on face features and selected style.
    
    Args:
        face_attributes: Dictionary with eye_shape, lip_type, skin_tone, skin_undertone, eyebrow_shape, face_shape.
        style: One of 'Natural', 'Full Face', or 'Glam'.
        
    Returns:
        Dictionary with categorized makeup recommendations.
    """
    eye_shape = face_attributes.get('eye_shape', 'Almond')
    lip_type = face_attributes.get('lip_type', 'Balanced')
    skin_tone = face_attributes.get('skin_tone', 'Medium')
    skin_undertone = face_attributes.get('skin_undertone', 'Neutral')
    eyebrow_shape = face_attributes.get('eyebrow_shape', 'Arched')
    face_shape = face_attributes.get('face_shape', 'Oval')
    
    recommendations = {
        'foundation': [],
        'eyes': [],
        'lips': [],
        'cheeks': [],
        'eyebrows': [],
        'techniques': [],
        'feature_tips': [],
        'style': style
    }
    
    # Foundation & base — tailored to skin tone, undertone, and style
    recommendations['foundation'] = _get_foundation_recommendations(style, skin_tone, skin_undertone)
    
    # Eye makeup — tailored to eye shape and style
    recommendations['eyes'] = _get_eye_recommendations(style, eye_shape)
    
    # Lip makeup — tailored to lip type, undertone, and style
    recommendations['lips'] = _get_lip_recommendations(style, lip_type, skin_undertone)
    
    # Cheek & contour — tailored to face shape, undertone, and style
    recommendations['cheeks'] = _get_cheek_recommendations(style, face_shape, skin_undertone)
    
    # Eyebrow tips — tailored to eyebrow shape and style
    recommendations['eyebrows'] = _get_eyebrow_recommendations(style, eyebrow_shape)
    
    # Technique tips based on style
    recommendations['techniques'] = _get_technique_tips(style)
    
    # Feature-specific summary tips
    recommendations['feature_tips'] = _get_feature_tips(eye_shape, lip_type, skin_tone, skin_undertone, eyebrow_shape, face_shape)
    
    return recommendations


# =============================================================================
# EYE MAKEUP — based on eye shape + style
# =============================================================================

def _get_eye_recommendations(style: str, eye_shape: str) -> list:
    """Generate eye makeup recommendations based on eye shape and style."""
    eyes = []
    
    # Eye shape specific tips
    if eye_shape == 'Almond':
        if style == 'Natural':
            eyes.append("Thin brown eyeliner along the upper lash line — your almond shape is versatile, keep it subtle")
            eyes.append("Light wash of warm taupe or champagne shadow on the lid")
            eyes.append("One coat of brown mascara for defined but natural lashes")
        elif style == 'Full Face':
            eyes.append("Defined winged eyeliner to accentuate your almond shape")
            eyes.append("Medium-toned crease color with a deeper outer V for dimension")
            eyes.append("Volumizing mascara on top and bottom lashes")
            eyes.append("Soft shimmer on the inner corner to brighten")
        elif style == 'Glam':
            eyes.append("Bold winged liner or graphic liner — almond eyes carry dramatic shapes beautifully")
            eyes.append("Smokey eye with deep charcoal or plum, blended outward")
            eyes.append("Dramatic false lashes for maximum impact")
            eyes.append("Glitter or metallic accent on the center of the lid")
    
    elif eye_shape == 'Round':
        if style == 'Natural':
            eyes.append("Extend eyeliner slightly outward to elongate your round eyes")
            eyes.append("Soft brown shadow in the outer corner, blended horizontally")
            eyes.append("Curl lashes and apply mascara focusing on the outer corners")
        elif style == 'Full Face':
            eyes.append("Cat-eye liner to add length and lift to your round eyes")
            eyes.append("Extend eyeshadow past the outer corner in a horizontal sweep")
            eyes.append("Tightline the upper waterline with brown pencil for definition")
            eyes.append("False lashes with longer outer fibers to elongate")
        elif style == 'Glam':
            eyes.append("Dramatic cat-eye with a sharp, elongated wing")
            eyes.append("Dark smokey shadow extended well past the outer corner")
            eyes.append("Full false lashes with extra length on the outer edges")
            eyes.append("Deep outer V with a bright inner corner highlight for contrast")
    
    elif eye_shape == 'Hooded':
        if style == 'Natural':
            eyes.append("Apply eyeshadow above the crease so it shows when eyes are open")
            eyes.append("Thin eyeliner on the upper lash line, slightly winged")
            eyes.append("Mascara focused on the center lashes to open up the eye")
        elif style == 'Full Face':
            eyes.append("Blend eyeshadow higher on the lid, above the natural crease")
            eyes.append("Thin, extended winged liner visible above the hood")
            eyes.append("Matte transition shade above the crease for depth")
            eyes.append("Curl lashes well and use waterproof mascara to avoid smudging")
        elif style == 'Glam':
            eyes.append("Place your smokey shadow above the crease for maximum visibility")
            eyes.append("Sharp, thin winged liner that extends past the hood")
            eyes.append("Strip false lashes (not cluster) for a clean, lifted look")
            eyes.append("Bright inner corner highlight to draw attention upward")
    
    elif eye_shape == 'Monolid':
        if style == 'Natural':
            eyes.append("Thin eyeliner on the upper lash line, visible above any natural fold")
            eyes.append("Soft matte shadow in warm tones, blended upward for depth")
            eyes.append("Curl lashes thoroughly and apply mascara to open the eye")
        elif style == 'Full Face':
            eyes.append("Build eyeshadow with matte tones, blending upward and outward")
            eyes.append("Thicker eyeliner wing to create the illusion of a crease")
            eyes.append("Use an eyelash curler before mascara for maximum lift")
            eyes.append("Matte crease color placed higher than the natural fold")
        elif style == 'Glam':
            eyes.append("Graphic liner or bold wing — monolids are a canvas for creative liner")
            eyes.append("Layered matte shadows with a pop of shimmer on the center lid")
            eyes.append("Dramatic false lashes to add dimension and openness")
            eyes.append("Colorful liner (blue, purple, green) for a standout glam look")
    
    elif eye_shape == 'Downturned':
        if style == 'Natural':
            eyes.append("Slight upward flick of eyeliner to counter the downward shape")
            eyes.append("Light shadow on the center of the lid to lift the eye")
            eyes.append("Mascara focused on the outer corners for a lifting effect")
        elif style == 'Full Face':
            eyes.append("Cat-eye liner with an upward angle to lift and balance")
            eyes.append("Place the darkest shadow on the outer upper corner, not lower")
            eyes.append("Avoid heavy lower-lid shadow which emphasizes the downturn")
            eyes.append("False lashes with longer outer fibers to create a lift")
        elif style == 'Glam':
            eyes.append("Sharp, high cat-eye wing to dramatically lift the eye shape")
            eyes.append("Smokey eye concentrated on the upper lid and outer corner")
            eyes.append("Dramatic lifted false lashes for a cat-eye effect")
            eyes.append("Bright inner corner highlight to draw the eye upward")
    
    elif eye_shape == 'Upturned':
        if style == 'Natural':
            eyes.append("Soft, straight eyeliner to balance the natural upward tilt")
            eyes.append("Warm neutral shadow blended evenly across the lid")
            eyes.append("Natural mascara — your upturned shape already looks lifted")
        elif style == 'Full Face':
            eyes.append("Follow the natural upward angle with a soft wing")
            eyes.append("Deeper shadow on the outer corner to enhance the lift")
            eyes.append("Volumizing mascara to complement the natural cat-eye shape")
        elif style == 'Glam':
            eyes.append("Embrace the natural cat-eye with a bold, extended wing")
            eyes.append("Smokey shadow following the upward angle for drama")
            eyes.append("Full false lashes that follow the upward tilt")
            eyes.append("Metallic or glitter shadow on the lid for extra glam")
    
    else:
        # Default fallback
        if style == 'Natural':
            eyes.append("Soft brown eyeliner and warm neutral eyeshadow")
            eyes.append("One coat of mascara for natural definition")
        elif style == 'Full Face':
            eyes.append("Defined eyeliner with medium-toned eyeshadow")
            eyes.append("Volumizing mascara for a polished look")
        elif style == 'Glam':
            eyes.append("Bold eyeliner and dramatic eyeshadow")
            eyes.append("False lashes for maximum impact")
    
    return eyes


# =============================================================================
# LIP MAKEUP — based on lip type + undertone + style
# =============================================================================

def _get_lip_recommendations(style: str, lip_type: str, skin_undertone: str = 'Neutral') -> list:
    """Generate lip makeup recommendations based on lip type, undertone, and style."""
    lips = []
    
    # Undertone-based shade recommendations
    undertone_shades = {
        'Cool': {
            'Natural': 'rose, mauve, or berry-tinted balm',
            'Full Face': 'blue-based red, berry, or plum',
            'Glam': 'deep burgundy, wine, or cool-toned fuchsia'
        },
        'Warm': {
            'Natural': 'peach, coral, or warm nude-tinted balm',
            'Full Face': 'orange-based red, terracotta, or warm coral',
            'Glam': 'rich brick red, warm cinnamon, or golden bronze'
        },
        'Neutral': {
            'Natural': 'soft pink-nude or rose-tinted balm',
            'Full Face': 'true red, rose, or soft mauve',
            'Glam': 'classic red, deep rose, or metallic nude'
        },
        'Olive': {
            'Natural': 'terracotta, warm rose, or muted coral balm',
            'Full Face': 'brick red, terracotta, or warm berry',
            'Glam': 'deep terracotta, rust, or warm plum'
        }
    }
    
    shade_rec = undertone_shades.get(skin_undertone, undertone_shades['Neutral'])
    
    if lip_type == 'Full':
        if style == 'Natural':
            lips.append("Sheer tinted balm in {} — your full lips look great with minimal product".format(shade_rec[style]))
            lips.append("Skip lip liner; let your natural shape shine")
            lips.append("Clear gloss for a hydrated, plump finish")
        elif style == 'Full Face':
            lips.append("Bold matte lipstick in {} — your full lips are a statement".format(shade_rec[style]))
            lips.append("Define edges with a matching lip liner for precision")
            lips.append("Your {} undertone looks best with these shades".format(skin_undertone.lower()))
        elif style == 'Glam':
            lips.append("Oversized dramatic lip in {} for maximum impact".format(shade_rec[style]))
            lips.append("Sharp, defined edges with lip liner for a high-fashion look")
            lips.append("Layer gloss in the center for extra dimension")
    
    elif lip_type == 'Thin':
        if style == 'Natural':
            lips.append("Slightly overline your lips with a nude lip liner for a fuller look")
            lips.append("Sheer, glossy lipstick in {} to create the illusion of volume".format(shade_rec[style]))
            lips.append("Apply a touch of highlighter on the cupid's bow")
        elif style == 'Full Face':
            lips.append("Overline slightly with lip liner, then fill with {} for depth".format(shade_rec[style]))
            lips.append("Matte lipstick to add fullness")
            lips.append("Concealer around the lips for a sharp, defined edge")
        elif style == 'Glam':
            lips.append("Dramatic overlining with {} for maximum impact".format(shade_rec[style]))
            lips.append("Layer a glossy top coat over matte lipstick for dimension")
            lips.append("Oversized lip liner in a deeper shade, blotted center for fullness")
    
    elif lip_type == 'Balanced':
        if style == 'Natural':
            lips.append("Tinted lip balm in {} for a healthy, natural look".format(shade_rec[style]))
            lips.append("Subtle lip liner to define without overdoing it")
        elif style == 'Full Face':
            lips.append("Classic lipstick in {} — perfect for your balanced lips".format(shade_rec[style]))
            lips.append("Lip liner to define and prevent feathering")
        elif style == 'Glam':
            lips.append("Bold lip in {} with sharp, defined edges".format(shade_rec[style]))
            lips.append("Layered lipstick with gloss center for a 3D effect")
    
    elif lip_type == 'Cupid-bow':
        if style == 'Natural':
            lips.append("Highlight your defined cupid's bow with a touch of shimmer")
            lips.append("Sheer lipstick in {} that follows your natural lip shape".format(shade_rec[style]))
        elif style == 'Full Face':
            lips.append("Emphasize the cupid's bow with precise lip liner")
            lips.append("Matte lipstick in {} to make the bow stand out".format(shade_rec[style]))
        elif style == 'Glam':
            lips.append("Dramatic lip in {} with extra definition on the cupid's bow".format(shade_rec[style]))
            lips.append("Oversized liner on the bow for a pin-up glam effect")
    
    elif lip_type == 'Thick-bottom':
        if style == 'Natural':
            lips.append("Sheer gloss in {} on the bottom lip to enhance natural fullness".format(shade_rec[style]))
            lips.append("Soft nude liner on the top lip to balance the proportion")
        elif style == 'Full Face':
            lips.append("Bold {} on the bottom lip, slightly softer on top for balance".format(shade_rec[style]))
            lips.append("Define the top lip with liner to even out the proportion")
        elif style == 'Glam':
            lips.append("Ombre lip: darker {} on bottom, lighter on top for dramatic effect".format(shade_rec[style]))
            lips.append("Glossy bottom lip with matte top for dimension")
    
    else:
        if style == 'Natural':
            lips.append("Tinted lip balm in {} for a natural, healthy look".format(shade_rec[style]))
        elif style == 'Full Face':
            lips.append("Bold lipstick in {} with defined edges".format(shade_rec[style]))
        elif style == 'Glam':
            lips.append("Dramatic lip in {} with sharp definition".format(shade_rec[style]))
    
    return lips


# =============================================================================
# FOUNDATION & BASE — based on skin tone + undertone + style
# =============================================================================

def _get_foundation_recommendations(style: str, skin_tone: str, skin_undertone: str = 'Neutral') -> list:
    """Generate foundation recommendations based on skin tone, undertone, and style."""
    foundation = []
    
    # Undertone-specific foundation tips
    undertone_tips = {
        'Cool': {
            'foundation': 'Look for foundations labeled "cool," "pink," or "rose" undertone',
            'concealer': 'Pink or lavender color corrector neutralizes dark circles',
            'highlighter': 'Cool-toned highlighter: silver, pearl, or icy pink',
            'blush': 'Berry, rose, or cool pink blush shades'
        },
        'Warm': {
            'foundation': 'Look for foundations labeled "warm," "golden," or "yellow" undertone',
            'concealer': 'Peach or orange color corrector neutralizes dark circles',
            'highlighter': 'Warm-toned highlighter: gold, peach, or honey',
            'blush': 'Peach, coral, or warm apricot blush shades'
        },
        'Neutral': {
            'foundation': 'Look for foundations labeled "neutral" undertone — balanced pink and gold',
            'concealer': 'Neutral or peach concealer for under-eye brightening',
            'highlighter': 'Champagne or soft gold highlighter suits neutral undertones',
            'blush': 'Rose, soft pink, or mauve blush shades'
        },
        'Olive': {
            'foundation': 'Look for foundations with green/olive undertones to avoid orange or ashy cast',
            'concealer': 'Green color corrector for redness, then neutral concealer on top',
            'highlighter': 'Gold or bronze highlighter complements olive undertones',
            'blush': 'Terracotta, warm rose, or muted berry blush shades'
        }
    }
    
    ut = undertone_tips.get(skin_undertone, undertone_tips['Neutral'])
    
    if skin_tone == 'Fair':
        if style == 'Natural':
            foundation.append("Lightweight tinted moisturizer in a fair shade — {}".format(ut['foundation']))
            foundation.append("Cream concealer only where needed — under eyes and blemishes")
            foundation.append("Translucent setting powder for a natural, non-cakey finish")
        elif style == 'Full Face':
            foundation.append("Medium coverage foundation in a fair shade — {}".format(ut['foundation']))
            foundation.append("{} for dark circles".format(ut['concealer']))
            foundation.append("{} to complement your {} undertone".format(ut['blush'], skin_undertone.lower()))
        elif style == 'Glam':
            foundation.append("Full coverage foundation in your exact fair shade — {}".format(ut['foundation']))
            foundation.append("Color corrector for any redness or discoloration")
            foundation.append("{} for a luminous glow".format(ut['highlighter']))
    
    elif skin_tone == 'Light':
        if style == 'Natural':
            foundation.append("Lightweight BB cream — {}".format(ut['foundation']))
            foundation.append("Spot concealer for a flawless-but-natural look")
        elif style == 'Full Face':
            foundation.append("Medium coverage foundation — {}".format(ut['foundation']))
            foundation.append("Concealer one shade lighter for under-eye brightening")
        elif style == 'Glam':
            foundation.append("Full coverage foundation for a flawless, airbrushed base — {}".format(ut['foundation']))
            foundation.append("{} on cheekbones and brow bone".format(ut['highlighter']))
    
    elif skin_tone == 'Medium':
        if style == 'Natural':
            foundation.append("Tinted moisturizer — {}".format(ut['foundation']))
            foundation.append("Light concealer for a fresh, even complexion")
        elif style == 'Full Face':
            foundation.append("Medium to full coverage foundation — {}".format(ut['foundation']))
            foundation.append("Contour one shade deeper for definition")
        elif style == 'Glam':
            foundation.append("Full coverage, long-wear foundation — {}".format(ut['foundation']))
            foundation.append("{} for a radiant finish".format(ut['highlighter']))
    
    elif skin_tone == 'Olive':
        if style == 'Natural':
            foundation.append("Foundation with green/olive undertones to avoid orange or pink cast")
            foundation.append("Light concealer to brighten without masking your natural tone")
            foundation.append("{} complements your olive skin beautifully".format(ut['blush']))
        elif style == 'Full Face':
            foundation.append("Full coverage foundation matching your olive undertone")
            foundation.append("Terracotta or warm-toned contour to complement olive skin")
        elif style == 'Glam':
            foundation.append("Flawless full coverage with olive undertone match")
            foundation.append("{} for a warm, luminous glow".format(ut['highlighter']))
    
    elif skin_tone == 'Tan':
        if style == 'Natural':
            foundation.append("Lightweight foundation — {}".format(ut['foundation']))
            foundation.append("Concealer to even out any discoloration")
        elif style == 'Full Face':
            foundation.append("Medium to full coverage foundation — {}".format(ut['foundation']))
            foundation.append("Deep contour for sculpted definition on tan skin")
        elif style == 'Glam':
            foundation.append("Full coverage foundation with a radiant finish — {}".format(ut['foundation']))
            foundation.append("{} for a warm, glowing look".format(ut['highlighter']))
    
    elif skin_tone == 'Dark':
        if style == 'Natural':
            foundation.append("Lightweight foundation with rich, deep undertones (avoid ashy shades) — {}".format(ut['foundation']))
            foundation.append("Concealer matching your exact shade for natural coverage")
        elif style == 'Full Face':
            foundation.append("Full coverage foundation in a deep, rich shade — {}".format(ut['foundation']))
            foundation.append("Contour that is deeper but not ashy for definition")
        elif style == 'Glam':
            foundation.append("Full coverage, long-wear foundation — {}".format(ut['foundation']))
            foundation.append("{} for a radiant, luminous finish".format(ut['highlighter']))
            foundation.append("Avoid light-colored contour; use a deep, warm shade")
    
    else:
        if style == 'Natural':
            foundation.append("Lightweight tinted moisturizer — {}".format(ut['foundation']))
        elif style == 'Full Face':
            foundation.append("Medium to full coverage foundation — {}".format(ut['foundation']))
        elif style == 'Glam':
            foundation.append("Full coverage foundation — {}".format(ut['foundation']))
    
    return foundation


# =============================================================================
# CHEEK & CONTOUR — based on face shape + undertone + style
# =============================================================================

def _get_cheek_recommendations(style: str, face_shape: str, skin_undertone: str = 'Neutral') -> list:
    """Generate cheek makeup recommendations based on face shape, undertone, and style."""
    cheeks = []
    
    # Undertone-based blush/contour shade recommendations
    undertone_cheek = {
        'Cool': {
            'blush': 'berry, rose, or cool pink',
            'contour': 'cool-toned, taupe contour',
            'highlighter': 'silver, pearl, or icy pink highlighter'
        },
        'Warm': {
            'blush': 'peach, coral, or warm apricot',
            'contour': 'warm, sun-kissed contour',
            'highlighter': 'gold, peach, or honey highlighter'
        },
        'Neutral': {
            'blush': 'rose, soft pink, or mauve',
            'contour': 'neutral-toned contour',
            'highlighter': 'champagne or soft gold highlighter'
        },
        'Olive': {
            'blush': 'terracotta, warm rose, or muted berry',
            'contour': 'warm terracotta contour',
            'highlighter': 'gold or bronze highlighter'
        }
    }
    
    uc = undertone_cheek.get(skin_undertone, undertone_cheek['Neutral'])
    
    if face_shape == 'Round':
        if style == 'Natural':
            cheeks.append("Cream blush in {} applied diagonally from apples to temples for a lifting effect".format(uc['blush']))
            cheeks.append("Subtle {} on the highest point of cheekbones".format(uc['highlighter']))
        elif style == 'Full Face':
            cheeks.append("{} below the cheekbones to create definition and angles".format(uc['contour']))
            cheeks.append("Blush in {} swept diagonally upward, not horizontally".format(uc['blush']))
            cheeks.append("{} on the top of cheekbones for a sculpted look".format(uc['highlighter']))
        elif style == 'Glam':
            cheeks.append("Strong {} along jawline and cheek hollows for dramatic definition".format(uc['contour']))
            cheeks.append("Bold {} blush placed high and swept back".format(uc['blush']))
            cheeks.append("{} for a dramatic, glowing finish".format(uc['highlighter']))
    
    elif face_shape == 'Square':
        if style == 'Natural':
            cheeks.append("Soft circular blush in {} application to soften the jawline".format(uc['blush']))
            cheeks.append("Subtle {} on cheekbones".format(uc['highlighter']))
        elif style == 'Full Face':
            cheeks.append("Softer {} to avoid harsh lines on a strong jawline".format(uc['contour']))
            cheeks.append("Blush in {} in a circular motion on the apples of cheeks".format(uc['blush']))
        elif style == 'Glam':
            cheeks.append("Soft {} around the jaw to balance the strong angles".format(uc['contour']))
            cheeks.append("Bold {} blush with a rounded application".format(uc['blush']))
    
    elif face_shape == 'Long':
        if style == 'Natural':
            cheeks.append("Horizontal blush in {} across the apples to add width".format(uc['blush']))
            cheeks.append("Subtle {} on the center of the cheeks".format(uc['highlighter']))
        elif style == 'Full Face':
            cheeks.append("Blush in {} applied horizontally to shorten the appearance of the face".format(uc['blush']))
            cheeks.append("{} on the forehead and chin to balance length".format(uc['contour']))
        elif style == 'Glam':
            cheeks.append("Cross-hatch blush in {} to add width and dimension".format(uc['blush']))
            cheeks.append("{} on the top of forehead and bottom of chin".format(uc['contour']))
    
    elif face_shape == 'Oval':
        if style == 'Natural':
            cheeks.append("Cream blush in {} on the apples, blended upward".format(uc['blush']))
            cheeks.append("Light {} on cheekbones".format(uc['highlighter']))
        elif style == 'Full Face':
            cheeks.append("Balanced {} and {} blush for a polished look".format(uc['contour'], uc['blush']))
            cheeks.append("{} on cheekbones and brow bone".format(uc['highlighter']))
        elif style == 'Glam':
            cheeks.append("Dramatic {} with bold {}".format(uc['contour'], uc['highlighter']))
            cheeks.append("Intense {} blush for a striking, balanced look".format(uc['blush']))
    
    elif face_shape == 'Heart':
        if style == 'Natural':
            cheeks.append("Blush in {} on the apples, blended downward toward the jaw".format(uc['blush']))
            cheeks.append("Subtle {} on the cheekbones".format(uc['highlighter']))
        elif style == 'Full Face':
            cheeks.append("{} along the jawline to balance a wider forehead".format(uc['contour']))
            cheeks.append("Blush in {} placed lower on the cheeks for balance".format(uc['blush']))
        elif style == 'Glam':
            cheeks.append("Strong {} on the jaw and sides of the forehead".format(uc['contour']))
            cheeks.append("Bold {} blush and {} for a balanced, dramatic look".format(uc['blush'], uc['highlighter']))
    
    elif face_shape == 'Diamond':
        if style == 'Natural':
            cheeks.append("Blush in {} on the apples, blended toward the temples".format(uc['blush']))
            cheeks.append("Soft {} on the high points".format(uc['highlighter']))
        elif style == 'Full Face':
            cheeks.append("{} on the cheekbones and forehead for balance".format(uc['contour']))
            cheeks.append("Blush in {} applied in a circular motion".format(uc['blush']))
        elif style == 'Glam':
            cheeks.append("Dramatic {} to soften the sharp cheekbones".format(uc['contour']))
            cheeks.append("Bold {} on the center of the face".format(uc['highlighter']))
    
    else:
        if style == 'Natural':
            cheeks.append("Soft cream blush in {} on the apples of the cheeks".format(uc['blush']))
        elif style == 'Full Face':
            cheeks.append("{} and {} blush for a defined, polished look".format(uc['contour'], uc['blush']))
        elif style == 'Glam':
            cheeks.append("Bold {} and dramatic {}".format(uc['contour'], uc['highlighter']))
    
    return cheeks


# =============================================================================
# EYEBROW TIPS — based on eyebrow shape + style
# =============================================================================

def _get_eyebrow_recommendations(style: str, eyebrow_shape: str) -> list:
    """Generate eyebrow recommendations based on eyebrow shape and style."""
    brows = []
    
    if eyebrow_shape == 'Straight':
        if style == 'Natural':
            brows.append("Brush brows upward with clear gel for a clean, natural look")
            brows.append("Fill sparse areas with light, hair-like strokes")
        elif style == 'Full Face':
            brows.append("Define the edges with a brow pencil for a polished shape")
            brows.append("Add a slight arch with pencil to create more dimension")
        elif style == 'Glam':
            brows.append("Bold, defined brows with sharp edges for a dramatic look")
            brows.append("Use brow pomade for a full, laminated effect")
    
    elif eyebrow_shape == 'Arched':
        if style == 'Natural':
            brows.append("Enhance the natural arch with light pencil strokes")
            brows.append("Clear brow gel to set and define")
        elif style == 'Full Face':
            brows.append("Define the arch with a brow pencil matching your hair color")
            brows.append("Fill in sparse areas for a complete, polished shape")
        elif style == 'Glam':
            brows.append("Sharp, high arch with bold definition for a striking look")
            brows.append("Brow pomade for a full, dramatic shape")
    
    elif eyebrow_shape == 'Rounded':
        if style == 'Natural':
            brows.append("Soft fill with a brow pencil, following the natural curve")
            brows.append("Clear gel to keep brows in place")
        elif style == 'Full Face':
            brows.append("Define the rounded shape with pencil, adding a slight arch")
            brows.append("Brow powder for a soft, filled-in look")
        elif style == 'Glam':
            brows.append("Bold, defined brows with a slight arch for balance")
            brows.append("Brow gel for a laminated, full effect")
    
    elif eyebrow_shape == 'Thin':
        if style == 'Natural':
            brows.append("Fill in with light, hair-like strokes to add natural fullness")
            brows.append("Brow powder for a soft, fuller appearance")
        elif style == 'Full Face':
            brows.append("Define and fill with a brow pencil for a more substantial look")
            brows.append("Slightly overline the top edge for added thickness")
        elif style == 'Glam':
            brows.append("Bold, thick brows with brow pomade for maximum impact")
            brows.append("Draw hair-like strokes at the tail for a complete shape")
    
    elif eyebrow_shape == 'Full':
        if style == 'Natural':
            brows.append("Brush and set with clear gel — your full brows are already great")
            brows.append("Lightly trim any stray hairs for a clean look")
        elif style == 'Full Face':
            brows.append("Define the edges with a brow pencil for a polished shape")
            brows.append("Brow gel to set and enhance the fullness")
        elif style == 'Glam':
            brows.append("Sharp, defined edges with brow pomade for a dramatic look")
            brows.append("Laminated brow gel for a full, sculpted effect")
    
    elif eyebrow_shape == 'S-shaped':
        if style == 'Natural':
            brows.append("Follow the natural S-curve with light pencil strokes")
            brows.append("Clear gel to set the unique shape")
        elif style == 'Full Face':
            brows.append("Enhance the S-curve with defined pencil work")
            brows.append("Brow powder to fill and soften the shape")
        elif style == 'Glam':
            brows.append("Bold, defined S-shaped brows for a unique, striking look")
            brows.append("Brow pomade for a sharp, dramatic finish")
    
    else:
        if style == 'Natural':
            brows.append("Brush and fill brows lightly for a natural look")
        elif style == 'Full Face':
            brows.append("Define and fill brows for a polished appearance")
        elif style == 'Glam':
            brows.append("Bold, defined brows for a dramatic finish")
    
    return brows


# =============================================================================
# TECHNIQUE TIPS — based on style
# =============================================================================

def _get_technique_tips(style: str) -> list:
    """Generate technique tips based on selected style."""
    techniques = []
    
    if style == 'Natural':
        techniques.append("Blend everything thoroughly for a seamless, skin-like finish")
        techniques.append("Use your fingers to warm up cream products for better blending")
        techniques.append("Less is more — build coverage gradually where needed")
        techniques.append("Set only the T-zone to maintain a natural dewy look")
    elif style == 'Full Face':
        techniques.append("Use a damp beauty sponge for flawless foundation application")
        techniques.append("Set with powder before applying cream products on top")
        techniques.append("Blend contour in circular motions for natural shadows")
        techniques.append("Use setting spray between layers for longer wear")
    elif style == 'Glam':
        techniques.append("Prep skin thoroughly with primer for maximum longevity")
        techniques.append("Bake under eyes and along jawline for a sharp finish")
        techniques.append("Layer products thin and build intensity gradually")
        techniques.append("Use color corrector before foundation for perfect base")
        techniques.append("Finish with a strong setting spray to lock the look")
    
    return techniques


# =============================================================================
# FEATURE SUMMARY TIPS
# =============================================================================

def _get_feature_tips(eye_shape: str, lip_type: str, skin_tone: str, skin_undertone: str, eyebrow_shape: str, face_shape: str) -> list:
    """Generate a summary of feature-specific makeup tips."""
    tips = []

    eye_advice = (
        'elongates the shape outward' if eye_shape in ['Round', 'Downturned'] else
        'follows the natural upward angle' if eye_shape == 'Upturned' else
        'accentuates your natural shape'
    )
    tips.append(f"Your {eye_shape.lower()} eyes look best with eyeliner that {eye_advice}")

    lip_advice = (
        'embrace bold colors that make a statement' if lip_type == 'Full' else
        'use lip liner to create the illusion of fullness' if lip_type == 'Thin' else
        'highlight your defined cupid\'s bow' if lip_type == 'Cupid-bow' else
        'balance the proportions with strategic liner' if lip_type == 'Thick-bottom' else
        'your lips are versatile — experiment with different styles'
    )
    tips.append(f"With {lip_type.lower()} lips, {lip_advice}")

    undertone_advice = (
        'stick to cool-toned products: berry blushes, rose lipsticks, and silver/pearl highlighters' if skin_undertone == 'Cool' else
        'warm-toned products shine: peach/coral blush, golden highlighters, and warm lip shades' if skin_undertone == 'Warm' else
        'you have flexibility — both warm and cool tones work, but balanced shades look most natural' if skin_undertone == 'Neutral' else
        'earth tones, terracotta, and muted berry shades complement your olive undertone beautifully' if skin_undertone == 'Olive' else
        'match your product undertones carefully for the best results'
    )
    tips.append(f"For your {skin_tone.lower()} skin with {skin_undertone.lower()} undertones, {undertone_advice}")

    return tips
