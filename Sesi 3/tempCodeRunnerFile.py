_, binary = cv2.threshold(gray, 127, 255, cv2.THREST_BINARY)

# _, binary_inv = cv2.threshold(gray, 127, 255, cv2.THREST_BINARY_INV)

# _, tozero = cv2.threshold(gray, 127, 255, cv2.THREST_TOZERO)

# _, tozero_inv = cv2.threshold(gray, 127, 255, cv2.THREST_TOZERO_V)

# _, trunc = cv2.threshold(gray, 127, 255, cv2.THREST_TRUNC)

# _, otsu = cv2.threshold(gray, 127, 255, cv2.THREST_OTSU)

# import matplotlib.pyplot as plt

# image = [binary
# ,binary_inv
# ,tozero
# ,tozero_inv
# ,trunc
# ,otsu]

# titles = ["binary"
# ,"binary_inv"
# ,"tozero"
# ,"tozero_inv"
# ,"trunc"
# ,"otsu"]