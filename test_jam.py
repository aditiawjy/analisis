import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import scoreboard_reader
from clock_reader import MODEL, ClockReader, clock_box, clock_ink
from scoreboard_reader import BoardReader

GREEN,DARK = (20,250,105),(10,120,40)

# Real clock cells as PNG: EA FC (dark on green) and, last, eFootball (light on dark).
# In the first two the colon is so faint that the text seems to end there.
REAL = {
    "18:00":(
        "iVBORw0KGgoAAAANSUhEUgAAACUAAAAPCAIAAADsy5EEAAAFHUlEQVQ4ER3Ba29U1xUG4Hetvfc5M8eMPQYTEyATGzBJgUo4oSGQGpqLVCmVmg9I"
        "SatWfGgbJaFE/Wuo6UWq2obaoYIGBHbAGAiuweMxvgGO53LO2XuvVafPQ+evfNZ7pf5dH31X5EqwbJQgplL4wApjWYKwqjIDakEi4pzLQ8HWxOhT"
        "cioBRGAKAtpmbPQhIUtRrLUhBDBHIsMu8wl99PWnz44OLFfLdiyEUOWKghW2K57Z+FgkZJhZAAnBmUQRt5EhIWKQhmCtJaiXQGSYOMSQmSwEb4iJ"
        "SERgWQCG2yEV+sX1z1aP1lqVMgcCYhUOESAbVQpWImYgxigiqUtDFGOIwQC8eCK1ZCOiqhqQBQyUAVUNAjKsICUSqIIsbBYd/ermhZUjOxZctytC"
        "RDVObCSNMEnaCYVadmBVdZR2pSC2Xr0RaIwW7JIkaBTAEDFUy7xiTZ2zCOkiFKDNosuJo20gBrKC6fz0hUejyVpNcwkq4rpF2e76ItT66yatPH36"
        "vN1u17cN7hTLBauPwUTtbnb8VldVTTUdGBhInPN5r9Pe9Hm7CihTfe8eqmZdcInAAEFUta+w9NvbF+cbtpWFEoIyNG/P+itXUe079M67W1udlcXW"
        "0PCe9fv3jr//vmZJzppUqs9W1pv/+goDu6CARqTpxKnTt27d3Ho8n43s784/BOOl8fE9Y4daZS6JswQDVcRa6ejCnc9n9mKljlLZxkgrG99O/RsR"
        "R47+sOqS5uPFkUbj2n+ujr99tmd0qb1ZG6z75921u9+efOPHFeM6ve71qamTb01c+/IfI6dONg427s3OJMDig4fvnjv3X/JtwwbCUIYMeEcX71yc"
        "HXWPq6EAV5Szzc70F3+GmhPHX8usvTL1lQbNBgfGz77VS6jrmJjXFlraLo+NvuLYhKL856VLR078aPb618d++l62s395eSHkveVv7r/3yw/nqOhV"
        "EwsyEBPDgKT0h9nPZ/bTcs10oJr39pn02qU/UaBDjZHFhwuvHhzbN7znb5cvj715oqiY2ovDWV/fwuyDtYXm26cmOs82Yxmv/uWv42fO3pm7+4Px"
        "Yy+Njd6cvRHK3spC8ycffPAARZ66FGpFTfSDyOjCnd/PjdqlqvZABnGn1xuXvkDQxsiB9aW1fbuHDzZG/j45eeD1475q0531/v7+xbn5JwuLE2+c"
        "ztudop1PT04eO3V67v7dw4cPvzz28vS9W4X4jdaT0z//2aNYemdc1ARKKv0xpfMzH88fTFuZFlALTbr5gy8vAzzcGJFOufa49cLg0OrGxqsnX2uL"
        "39jaqtVqL/Tvuj05ldaHQuml9NbaiTNnZqan15utwV2Dz1ab4Dj85uvDo6OrvoThCgxDhNDnHf165nfNQ9mTKnqIpJJKXH70KEmS3fWhPltdXWxl"
        "NoHh3Y39AVh+uu6cG6oN5u3u0tJymqYV617cu1eZyl7+fGWt7OWuYjhzvKvWs6xIyjKvukSjiOWsdPSbbz5pjfU109D2JYDM2hA8GaNkNKhVQ6JE"
        "5EnJcFRiZiNgZlUVEWYOIYCJQaQKUWg0iSmYQCbo94xARIyz1TKlT298/PTAjrUkFFEBOIISCqKoICJmjj5YawF475O0GkKAfo+IXJJ0i9w5Z0Ai"
        "AoC2QYqiMM5KhLUJg0CiQsymUiT0yR/PdfZnHSsVthYE0UjwhpDYosiNMRFKoo6Nqgq0LEuXJADi/wUEa21ibCi9c6mIKKBMrFCFqsq2GAgsatKQ"
        "/g+o8O5qzBNo/AAAAABJRU5ErkJggg=="),
    "19:48":(
        "iVBORw0KGgoAAAANSUhEUgAAACUAAAAPCAIAAADsy5EEAAAFBElEQVQ4ESXB73NUZxUH8O8557n37l2ym82ym0gokSYQ4gRKcUCZdjq1Oh1HGd/4"
        "Tp1K6GhH+7fZF/aFSqfiCx1KtJ2hNAEaBhoS8qsJmxD2173P85xjHD8fem/xg+H0xOEx3u2+kCwFqYBSTr33AIjISA0RJGbG7KBG7AZlUalmZVkC"
        "CkBETJWNzSw6jqoMIWIzIoiZkVkKHqMq/Wbpw87Z5k6KfeuDRECAOZCPnpkTksKGREYQb5EgABuIiIc6YGZAHVw0FRCDiMxDoymT81Gd5AAIRFCn"
        "OG5Vur70x/1zrU0XOtovNaYucWAGR1MoEDVNxRDLWAJMkkUckYBAOKIAgoaEE4vqEIXhfSGJI0oHIZDLI/5HoM7QDFW6/tUHO9Oj21XtxaisFUph"
        "URUCYjgyJI7L0E9EAqgblJxTwhGn0RdFekRS7yMREItjWSqgADvUsjQuDMriGAySaKNlha4v/37nTGMz9QMfEsfo+cO9PUS02+1QWKfTKX2/2WyM"
        "t1p9CwOxgRmAjIR7xcG3expirTZaHx3d3d315VCctdvtXix9nlleLaKBRBgMQsSIT+i3S79bO5V36uI1xn6xcf9R7/YdZPnUD9943jnsHRxMTZ9e"
        "W16+8MbVkFE6ORaYzGDd4dM7y/3bi0gq89eu1Zv1zz692Z4+vbu+OjE7E6vpxPk5j6SPaIaUhEABOlKk9N69he0zja0sBNNMyW+/uP+XT0Aye+ny"
        "yr37M+cvHh9r/fvO4uzc2WESaSLfH748OTFpnf43t74snu25PL9y9cro+Nint/7202vvfn73P9/57qkD8rW5V7vCpRGTS8AMKi3WfEoL9248m6lv"
        "5vFIEqw2pM8+/itB5r93vijt0cPHJ05Oba2uzr7+mk+1NtPq+n6m9OCjm2++9s7SPz8X5+Zfv9CYbP7j9q2hdoMVb/34ncExN2zXB0kygJZRc0kE"
        "FAx1n9HC3YXNc2NbFS0suDI2Q/qvP/0ZlFy+dKUxNr7/oqfG9x88ODd3po/h+LlXhn7Yebqx+vfF9DApn2wikZGZU66e9jD4wY8ubzx/tvpoBbXK"
        "/C/ePXTcB4iSBCw4wqNlSteX3l97dWQjj0bk1OqlLH70MTi9eOH7jVrrxcuusnz9aGVq6hXkXJ9qG+n6yje7dx/iEHi8jiyhyYlac+Swv//mz99+"
        "sv54a/UJcpn72U+KSt61GIkzOAYYUisc/Xr5xtbs2IbzJYw0ZEM8/OQWTE6empHIz9Y2Gq2xzvbWlbff6sZh14X1nc35i5fisNTD4coXX0K1PT5x"
        "vDb69cqD9mTr+f4uk6UjlbNXL0fKDlBEkIABELjaZ/rV0sLWdH0rtyECgBqyzdW1lJNWrdnIamurT6P5WrN+4sQJwD19uROdQ+pSSWFxb3srEdcc"
        "qbeqjc2NDR9LH4qRagWZy8caJaznA0icc2ZGJHmP6f2vbuycaXxboQMdKiNB4oM3guPEeQczSaiIA2YWkdKbgp1zqoGhSqowVXWcBK8iEtRDIokU"
        "GohEohMIk6kqs6uWCX34xULn9GjnGL0sC2MC2IiiKbMjY1Ul80C0I9FEEpEklB5QFhDBa+TEhahKLJCI6K10WVqWpTN2lmiIlSSFmQHVmNMfbv6y"
        "PznSz9kiGCRKDMBYCYWWZupiNA34P5Iyap7n6ktDJEOMHkxeI7FzlkTEkkp2oqps4lxqRlAjoqAxs+p/ATQ60lWRkOqjAAAAAElFTkSuQmCC"),
    "58:40":(
        "iVBORw0KGgoAAAANSUhEUgAAACIAAAANCAIAAABD3yt2AAAEcUlEQVQ4EQ3B7W9TVRgA8Oc559x7295L165dR9gmQ0rBugEujLEx"
        "Nl6moib4wZgQYwKKiX+L0YRA/OIfYULMTATCixJn+KCEKG8bsK7r1sHadX25vW/nnEd+P7x0eS6yIX24UNuVqiXAE8oNfMEsDogE"
        "UspYLA5ahaEfi8WUIkLUmhCREN7gKAA0BwyCQAjBDBFGSghBWnNABii1UibHS5dPtzHMTI5UC+l1h5rSA8ZAa8E4Ko1IWggpQ5ML"
        "UFqSRCaAcakJGH+DJCApUJpzTkQKCIQBwEADIwCS3GA+RHjh++muoMyJQy8PJCu26kgfUNs8plVgcaEBAlAIjGktGBcA3chnhqWB"
        "eUoCMCQwGU8gk1ISQ824H0WI3OKWxQxXdhQjYoDnv5sITJadPfhiv1NNQKBDUNJUoP2w3djuhoEWYnjPnsgPNivrXEW5XI4nEyEA"
        "GSKSkQVMeUGj/MpgPDc0QBwbzbbrugIwm+vDeNwDFXGNX/wwEZisd2Z0cV98I4GSJCi9tvTckNguV9JDu0EY+Xz+6cPH7cXFvrf2"
        "bD57fOTzc2jHIoFaKtnpPr59D56VAPDYVxebnvvkzi1jaChqNXlPz/ip2ZCzhurihSvToaD09OiTfGw9AT4EIFW9vGGEOuz4jmUn"
        "nZ6dmVzp0dL269rI3sJf9+6MfXRmpV6N9/bksr2P7//DmkH33yWIJebOf1Z+VS2VlufmTvvdzu3r84c//cTu698ItvHClWnFMT1V"
        "fFpwKrZ2KSAlZcszQqg8W06ZztZS6dDE8bDlPvnzPiiwMj1HP5hpRB2wreb21uqDR5PFsfu/3LQM8/DpmVbQCTzv6MSRen3z+o35"
        "vSenduX3bkRdvHh5hphOTxaX9u8oJ3VT+UQErcCU5JCZspw/btwd7B9YK1UGdw0U84Xffr02PDk2VHy7o6MHN69D04VtDxZfg4nm"
        "e+8O5Ic316qzsycajfrCwt2Rj085/X11CPHbH8+EFKXG31k64Kz26C3pEUL95arwtF9rpQx78+Gj8ffPrparrWYj4zir6+XRmcmV"
        "rY14LpXpy5oRJUJa+HkeCKbOnQVTLNy4ZSccz/NimR2jJ8c7hm6Dwm+unIwE9RwrPi/YK47cUh4iNctV4cpwc9tmsdrTpfG5D0vr"
        "1e2tes5Jrq0sH5ydKjdrVi6dzPYawJgf/XdtHkyrOHs8Ho//fev3uIj7vm/39Ramxzqm7gLh11dnXFTpqWKp4FQdqFFXa5VEM6Zw"
        "s1QREvuz/alUytWqWlmTHTebzWYGdr58VQ1MZiZtJEgIUXu+zIEG8/sICNxw9cWK7SRzuwfbFAQCfVB46adTLa4yk8XlIXPdVk0V"
        "kACu2Q5ud/22gYwj11qjMBSQ1tIwjDCUxAUJg4BF0rOQJ0gDkIuaEGJoBoFSyBjnBIoQNSB+eXWqxaOdR0eaw8nXZuTqKARtmqbv"
        "+6ZpMsZIKiQEhkTEDB4EgckNzg0vCjUCIhoICWJh5CvLlECoQYhYhKiUQqU4Imn8H8eebl968JIbAAAAAElFTkSuQmCC"),
    "67:03":(
        "iVBORw0KGgoAAAANSUhEUgAAACIAAAANCAIAAABD3yt2AAAEZ0lEQVQ4ER3B21JTVxgA4P9fa+29k5DDFmMACyF4gASlKgFUBLTt"
        "FX2BTqfTdtSOz9KL3rTWGfsgzlhtudBasBa1ikqVM+EcTknIPqy1/lXt9+EX35/ZM2HbxT5dyJYj/ABIyiDpiCAIhJNUGkhLxpgG"
        "Q0SCM2MMfEAG4T1EJCIAQEQAMMYgIhEJIbQ2YNCgRYzjVz8U95g6dOHUbr5pJ2VXlASAuBCMIFCa8ANjDEObiDgaIqUMcYsTgDFG"
        "ay2EMMZorYUQRITMaK2RAzJBYCltHGbjjduf7AoZ7z85n4utJqCqyWI8BY5AINDaEDDBgJFh5j0Z2rYNaOqhr41yHMf3/XgkHuqA"
        "cy6lFELU/YNYNIbAqrKueQRQxDCCV3+5UrMp0X9ytj2yEocDIA7YRFEHYGm9pEj5MjySafJ9BQA7mxuOZTc2HY5GoySlUmp3bzvw"
        "/FQ8ZXHhJlNKqX2/ulfZ5xzdTCa0Y4Y5EWbh17dH6ha5F/Lv2p21BqwaxRXGdn2oe+/+eWofSYfValu+AFzsbu+pet1/8SLz2Uh7"
        "R9bh1tMnf9enX0MuB+ubgLzz9JmGZPzZoweNXSd25mYPnexKF7oCJjgw/PbWsB+B5IX826yzGseKkrbE1YmpqATHsVKpFOdWWy5X"
        "CQKtzNzUqwOvXvz00tTrqXzu+OTdO4nufFd3YXH6HQvU5sziwMCASEUtR7x8Msni0Uz/mapANAa/uXmpKpQ72D13Ir4WYxUprRCW"
        "74yBRADTerS1NPXmWLHYefbcxlb52fj42fNFt7V5ZX0lGYlOjo21fHw6l83OvJpGL9x8PvXld9cr2rs/9ntY3s71nYsVOmoON8bg"
        "1ZtD2+gnBwsLeXctyqrSFxJWn7zEmt+Scgd6zj57PHkQhJ19xZnSYq1Wu3RluOrVpQ4twSbu/9bc0dHZfuz18xcYqp319dHRUU/5"
        "tcDb2NpYWF4ofD7q2Vwag9d+Ht5hQexi12LeXY2AZ3QEBe7X49K8fDjRnmlanJruGxqJtWQe/Hr3o77etlyb9IPJiUc9A8W1pVL5"
        "35mE21h9OwuWPXB5mAk+8ecfzcc71vc2nXQ619sbMB6Qwqs3h8rgJYa65wvuikMKOBjNAmV54fzEZHNjev3NzKmLg8mWpvF795r7"
        "e1tbj5IfPn308FR/7+5mefX5q/ShdHlmDhoazg8NGgF/PR5vymU3KlvsSPpEzzmfDDGO12+N7BgvMViY7UwsRYkYRxA2CE4hlff2"
        "N8puwm1pbUPhzJQW3Uzati1UcrW00pHLKRlszS8LSamGBCK6mXTFOwCgrepOFdXRbEdda40cmcBrPw3VhDo82LPUmVqwgzqg5gIB"
        "BaClFEnFhK2NkVJbTlSBAgCOEIahsDhHxrRBTVHLhv8RgCc9I4AYAucGOAJjIPDGj5eVDen+/NZxt2SF+1qHaAA5Q4OabFsQ42Go"
        "HGZpbYgU5xwAkKPWmjFAAIFMKQVkhLCRQxiGwhGK9HsRO2oICeA/RB9c14tjaKkAAAAASUVORK5CYII="),
    "52:03":(
        "iVBORw0KGgoAAAANSUhEUgAAACIAAAANCAIAAABD3yt2AAAEZklEQVQ4ERXBWW9UZRgA4Pf9lrPMykynrZaWznTBoiEssUaQykUx"
        "EWP8A3jhrdH4E2hiSEyMJl6oP8MLL0BCNEqgJMUEbKmtQDtT2sKUWTtn5izfange/HLnBzHOHjU2rStTAGgBkAkgMTLCPB1bThlQ"
        "o5SgzBFace6ANmAsRaKUSnlekiSUUmutASDwiraWODTU0iE0a/mEyuMn20vNkmxg1zjSNQkHguBYZIm1yD0pwKHMmsSiMZxbwqTU"
        "DuM21owQimC0dpBaazUSiwAGLYJmWlqFFIk1VEFFFXCxvtQaVXXZQq5ywIQKmXU85iFSC1QC01a7CBJkdxAz33WInySRR1iaew5w"
        "D3ikA069tgiAsDRLEWDPTVOB4cSgNaD0jCrhe92ll/mopdpIrQgCx9Cg3lFhPJQ7UpmZjYTZ2qoN5XOu5x0plnpJP+V6YdDvtzpg"
        "jFLKIXRqohwp0RJhLw6TQViaGOszqwh4YNFoK8WMGcaLh0udnGhDN7Gy3WjZSJn6YSaVLfnp8rHK6uZ/7XqjNDTc3N6aW1yIRFL0"
        "07WnW52tJ5DLQZSAhvL0XK5YWH24AikPooiWx4tvzSqKKQC00igxpYbw44OrnRG1nzQSZvtRwtFtV/eOWF6k3vHyVG1nb+LoMSL1"
        "zV9/mbr4bvVZdW6yvHH7r6G5E8emKy+eN7hhza29+XPnowyPlVy7e69UHucnJkNmfDDEKq3iKVPEK/WvW6OqGtWlz/bbLdRoG/0i"
        "cV/cX337nfPHZ9/odDq3bvyWKebPfnBhe2d7JJ9fuX7j9KVFP5XpHA6ogPVbt698/oUg/I+VP1u3l+c/+7Sep31uHCvRSK2TKTuE"
        "X7W/rxX6T6J6n0rrMBsLP9AzQ0fvXv+9Mjbpevz+3/fzo8Mzb875xaw0mlC4d+NmduT1M6fOrq+u60RF7WBh4WJz0EuSCBK58axW"
        "vvx+wK0LBo2SJpw2Rbza//mBe7Brg4CJWn2XSaNfdjOSdjdq8+cX/ll9IA7q7kxlYrpCOHu8tnrh8ofVp1v7m9VsJhdUd8DzTp6Z"
        "L5VKy8vLhULBKPlShOVLCwMHXAIASqpoWuXxWvDjitus2rDH1H5rD4RQ9WYWneDf2qlzFzbWVsWLPVoZn5ydZoQ/frS+cPmj3dpu"
        "7eFmMZNv1+uAePLs6dHhkTt3lkeHR4SS9XgwuXgu8Zg2ghOrZXzcFPBa99tHuXhbiS7TAzmwKooOmlnKjg2PO0j3n++2D9vISGl0"
        "JONnDxqdsYmylSY5CGQUe56TesWTUvZ6fSllGIb+a8P9gh8zcCgjILWIKiKL34XfrPHBHtAB49340HOpE0dFP2PB9pIgBiWNNsak"
        "vRShnjGEgcuAOZJE/YEGTQhxKY21ZK5rCbrMtZR0rYiNogQ4YhqxojL4U/PaXtbZV6yHRFBAq9KgHbRKiX4yiKjRBDgQhzmAnADj"
        "hDNN0twHJbU1yBC06YWDGI3j+SnP11pHSWwAEik8RlMOG0tS/wMPjpGjqPjPvAAAAABJRU5ErkJggg=="),
    "81:44":(
        "iVBORw0KGgoAAAANSUhEUgAAACIAAAANCAIAAABD3yt2AAAEVklEQVQ4EQ3ByU+cZRgA8Od5l2+BgdkXpoVICWWVxu6t9ODVxOhN"
        "04OJiakx8Z/x4NWjxkNbSV2qMZomkm7atLTAUCqUFoZtZoDZvuVdHvv74Td7t5b7Xy21/0POy7wotAjQtmwYMqUZEAoiREtCMGW1"
        "sjETaMAgApEBbYQQOjaIxBgDhkQEwBigAYg5ceS8ZYZZDr9c+fZR70K7L7QSi24BY4x1EFodctKMSeEqpQGYEMKAUUZxB2MVEBlk"
        "xC28IVAoFQkhrLWMORaAEDTDiCEHp1f7IzqN16o/LOWWq7Abo0phwkevvlvN5gttayIgx3ES0B+BDklFWjmSh7qDaFwOQNZDTwAj"
        "sBx4ZLqMSwMiIBPYKGIUAWPk9Bp/XOfx852bK4XKerRG0iTJkxE1NmsMeG82I323HXTrjUapPCR9NwILjFQchM161DwaLJUllxIZ"
        "Wlur1Q5bzUQmnS4d74I5om6MEAAgyR7ljessfrZzvVKsrIVrIAzWu06XdlY3+7xEvbo1ODnRVVH96dPU6TPjM9NdqyTjjb3q+oN7"
        "sLV1/qMPPccnooP92sbGRqtRP3nxvJvLUcI/gjACFgEhCFfJcZ3Hq/vfPc+tbpoqQxus7/khNDZ2zkzPzN/+7e3Ll3KFgb/mbhbO"
        "veOl+o/CzkCh8Lqy3HnxArSZnb1ipeScV6vVra3XYas1c2WWZVIsnaybKOY8BiLgjpZjKoOfNL5fSi/u2V1uya1HiYgtzP0CFsFx"
        "3nv/g97+/p/mbo5eOps+Vnq9u22Nqq+vjxSKr5YqkydHue93onDxyZNzFy8+nJ8vToyOXb4QMW/XBjFjEaC1wLUzZTJ49ehGpX9h"
        "M96AONj74yEEkMyUTk3O/PvPo+Hh4Ww2e+f2z6OzZ3OD5QDh8d152N0Ba2FlW44Neok+Ytjer/mZZLD2Iv3uhdToCehPWuEpJiMA"
        "Y0hYb0Jn8OP966u5hc3gpcuoXam6AbSbQSFbWFtcGZ2eLpdLd369lRp9K13OWc/Pl/I27Ab1+vri0qVz56XjAQASHDYP7j+4d+L0"
        "jH+8HHLZ1kTCV0RkOUd3Sufw090fnxeWVlurvs9bK1tOBEeNg2K+9Hp5dWRyaiCf//vP35MjQ6lSNmZiYKhsVNRs1NYrlQtnz0jh"
        "W2MYYLvdfHz/7rFT06mhwZaxIeMaubGMMweNM66zeG1v7ll6eZPtGBYcgx4JemHhWbEwcFA7nJqYjjrdnb3tVDFLkgfG+L2JmCKG"
        "9rBeK2dLDBgDrlTQfKPTzBSK4LmRBcW4AWEIrOHCumMmj19t31hMv3waVUxP21MdBwmBK2Wl7DOGHCGFEIRgAQAloY1NzDkzVhER"
        "agKLHElrLaVwXQ+BK4uCSQSJwMkyAT1DURK/ePJ1Z8xZ6Cy28SApLKmQS0c4PUFMwnHDOGCMkQHJHACujLbcGtLEiBFIcKw2jpDS"
        "4WEYSsYFc9AiGQvAOHOtBgk92Y77PwZKbiSIvfGYAAAAAElFTkSuQmCC"),
    "59:36":(
        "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"),
    "66:15":(
        "iVBORw0KGgoAAAANSUhEUgAAAB0AAAAMCAIAAAAReyFmAAAD7ElEQVQ4ESXBXUxbVQAA4HPuzym9t/f2Qqn8tQhYyIgPzhBBkAi0"
        "ELJkFtpN4WGRxGyQxUXE7FkffAMSQFGESHiQkAqJMcyQwBIxYUJMTQwMgQ1YhYXfSctPaXvuveccl/h98Iq7xjRTgsgRQkzThJRx"
        "okAI4XkeQsgYQ0hgjHIcR5lJKeU4QIhBCElPd2BsMMY4KMTjcbtdwyliGEwAIs/zsCirhuMBz0OMsSgKl/G4JEmUMAAAxlgQBN3A"
        "iiKLIp9IxnkeEmLyAgQAUAL+ZxgmAxyEoiLZ4/EEYAJCFuhyvCuIvMhBxliaFTmdTozx8eERpVRVtaws5+7uLsZJABnPQ9PUU6kU"
        "L0CPx1PwalE4HBYEISPTmZmZiUTr85391cfrsqwAxsHcjDoAKaCE42FBQX57e/vGxtpkKCQIXGXlO8FgcGBgYGVlRZatlFK7XXW7"
        "3Zqm+f1+u13r6xvQNM3n85WWllIA/vpzeWryp93dfZ4TYZ7Da5hYEDjFJjc1vVddXTU4OLj7z7PMTEdXV9fBweHIyIiu6z6fz+Vy"
        "PXgwXVhYaLfb/f4mhNDIyPdITGtra3v468PDw+OF3x7hFEGipOsGzM2oo0xHSCx6Lf/+/c/Ozk8nJiY2n2xUV1d3dHRMT/8yOztL"
        "CKmv92qaNjkVEgROkqSqqmqv1zs8PAwY19nZlUymNtafriyvLy2FY//GVEWD2VoNgKYkW65da+j89JODg72Tk5O/V1eKi4tLr7x+"
        "dnZ2dHT01df9p6enmqZubj3RdV1VVb/f39ra2t3dTUx248b7l3EsS6oF2fr7B7efbmv2DOhyeA0jaVOszc3+O+0fRSLbGOPHq8sl"
        "JR6PpyQajcZisaGhoWg06nCkr62vEkIkSWpubm5paenp6SEmu37dn7g0VCVDssj9fYM7O89tNht0SJVWq+jOd92922GxiJNToUDA"
        "n5PrhBx7tLC4vb198+YH8/Pzup5yuVyhUCgWiymKEggEGhsbe3t74/FEdlbu/v5R+VtV9XUNX3z+5dbWM1VVYX6GlzFiU6R79z52"
        "u93hcPiNq6WUJbV0ZW9vf29v782rZTMzM5QCSZLm5ubOz88tFkttbe2tWx+OjY0Bxt2+fWd9bTMnJ+80ev7tN9+9eHFCKYAurZZS"
        "U7ZZy8rKgsFgXl5eJLL18/SPxcWFPl8DxwlLi3+Mj49jjBFCFxcXCKG0NGtFRUVtrXd0dDR+kQgEAuXlb3Mc//vC4vgPE4ZB4EsF"
        "WV5AyUsQQofDAQBMJBLJy0uEUHZ2DoTw5CSm6zqlVNdTAACe5yEEiqI4na9EIhHDIFarRZYlhCzHB8eMQUIIhPA/EVLaBexpA5wA"
        "AAAASUVORK5CYII="),
    # eFootball writes the first ten minutes as 4:29; the colon was read as a 1 (41:29).
    # The last one really has that 1, on a board just as narrow.
    "04:29":(
        "iVBORw0KGgoAAAANSUhEUgAAACAAAAAOCAIAAADBvonlAAAEcElEQVQ4ER3BXU8UZxQA4HPOOzsz7CwCu3wVsMVAl68gmooIFqIoagKN"
        "qTEhjbZp05jeNf4Tbe9N76ytoqGFVBvTlDQxJC3KBYLgB6AgwiouLLvLzLzvOVWeBxsTXQbZQmJkZGEECylWFAt9P+RQAW6Hga0sRGEx"
        "zGxZFipFRCKitUYkZnZdlxn8XD6X23ZdtzBW5Oe3wcA72FB+RBAUAYuAGCC0rYigoEDNh9UIMDs3p4iMCRGRCDyvsKyitCxRvpXLrq68"
        "QkWxqJcoLd/O59ffpFOpVBjqoqKiYDvUvgYAbKg8CooUiBYmYLIsHfig6FD7wcM9h1dfrtwcvunn87ZtB0Fg23bv0eNHjh0pLSlNZzaf"
        "zj2effL4k337W/ft51A/eDA5Ojo6++ix53np9KYTsREAk1W9sEPrABFt21JKOa597ty55ubGsbGx4eFbiUSitbWVyJqfn+/v729paZmc"
        "nIzH43V1dXNzT8rKylZfrRljamo+HB8fv359SGtNAkSEwPhx5TFSIO8ZESECItrb1nr+/Pl0en1oaGh2dqa6unpgYAAZ790bj8fjBQUF"
        "S0tLvb293d3dq6trjuOMjvyRy+XOnDm7uLh46dIPzJzNZhENkmBTVR8zAwCiMDOiuK779TdfNTQ0zMxMT01NpdPrqVSqra2NmR8+nNna"
        "zBSVFDc3NvWdPLG1uZXN5+r21K+urUWU/dGe2rt3/7p27RobcQsc388za2yq7AMQpZSI0VorC5PJ5MWL36+vr6dSa9Fo9MXS4tWrV+vq"
        "6oIgWF5eVkgHD3WcOnHSjRb88vOvG5ubnR2dHZ2HkvUNT58tXL7849TUlG3bnuf5vq+1xuaK44iolDIcAsCuXbGurq4LF7599OgRi6mt"
        "rb1//78bN26cPXsmk8kMDw8XFxcPDg5WVdXcuXNnbGxMqUhJSUlX5+H29vZnzxauXPkpvZFxHIeZEckYg62Vx0QEAIwJbdtOJEoaGxsH"
        "PusvLi6uqqp0HGfi/r+jo6O7d+/OZrOzszM9PT3d3d0LC8/Hx8c3NjZePF92Xff06c+jBd6t336fmJhQKgIAiiLGsDDi3g96mRkARIyI"
        "2E6koqLCdW3HcQ4cONDYlJyenh4ZGcnn89FotLDQGxz8orOz4+3bjWw2+3Jpeezvf6pqquvrky+XV27f/vNVas2ybBBiZiIlIthaeVTE"
        "AICI+L5vWHuepxSKSGlZ/J1MJrOysuz7ITPHYrGGZFN5RWkYGNu2U6tr8/OL8Xgi5u1683b99et1QSUizII7RBhbKj4FYK01MwOyUooI"
        "LMvKZjPRHWEYBkFgjGEmy7LUDiJ4J5/dDoIgYjlKRVjAdd2cHyAiEcF7LMDYt+80IIswIhIBM1sRCoIAAJRSRMQ7QAjRYgOAbIxGFCRh"
        "5ojlaBYAiBZ4Sql8Pi8iVkQZEwohM+OXp76zImSMEWFEDE1AgCwaEQFAa42ISimjhSgCACKsFAJqpRQihqFRlm2MEJFSCgCYNSICsBCK"
        "mP8BqVNmPkGOLYAAAAAASUVORK5CYII="),
    "08:00":(
        "iVBORw0KGgoAAAANSUhEUgAAACAAAAAOCAIAAADBvonlAAAEhUlEQVQ4ESXB61NUZRgA8Od53nPZG7vsIhdhNbkNICBkaWmD4poGaOjn"
        "EsG+l/W31DROM844NjLFGEo5mpdRJkP9gIYCH0RkQCIIcOSye87Zs+/7Pu3Y74fbiz4CAcSExESkVI6ZtdahYMCybSVlOpMxBFpWIOdL"
        "0zSVlqYpTNP0Zdb3sjmlbTOAeUDILKUkItM0tWRgQ2vGuuRRANBaK6UAQAgM2LZhUDKZDIeDy8vLCwsLUuWklMFASBhkWUY8HosnYq6b"
        "WVxc3NhIFyWKY7E4MTiOt7Ky6rpuQTjCWrBC1IwNyQ6llJTS81whRDgSLC8v7+4+vrulNRqN/r3wanh4+PbtW47jMLEQeCh18OjRj0vL"
        "tnieMzY2NjIysv+D/Xv3fijIGh19cvPGrann04FAIJfNCTCRAevKO5gVM/u+L4SIxaItLS2ne0/NvpxWSlVV75ifn+/vv1RfX48Gzs5N"
        "d3V1NDU3jI8/jURCW4qLJicnK7fvWF1ZQxQV5dufjP41MHA5vemEAiFQQIBYX9Gp3wLQRGTb1p49e3r7ep4+eWzb9q6WpqmpqcHBwRMn"
        "ujNe5umzx+3tB6Kx8NDQlerqyr3vv+d5nmXZg79c9X39+Wen5+bmv/v2eyftEpAlDAaNtaUdDAoR4S3TFM3NzWfO9BHo4uIirfXvN6/f"
        "vXu3tbXl9dprL5vu7j4uDBgautLUtLP9QFs6nbYs+8eLlxzH7znVt7L85ty5HzbXN5VSBEgMWFPSqbU0TROJlVKGQTWVVV+d/dK2bSLw"
        "ff/RowfXrl1LFBVms04obPX29iDB5csD7+5u7uronJ2dFcK8cf2mlHys69Ppl3MXLlx0HFdLhWwQEdaUdDIry7IYVF4waNdUVn39zdnx"
        "8fGlpX9aW1szmc3+/v7Ork+kzD4bH0ul2sPh4G+/Xqmrqzt2vHNycjIYKBgZeaAVtLenJiee/zTw88bGJjKZhk0gsK60A0AbhqGUYuaC"
        "gnBjY+OZL/pWl1fW198kk8nFpYXz58+nUu1SZWdmpg8ebKusemdyfCIeL6ytrR0dHa2qqt3cyCCKRFHxnTt37t0bdhxHCFPmAJGwvuwI"
        "ABCRUgoJIpFIRUXFyZPdjQ07GdTExMTDhyP3798vKIhIKQsioVSqfd++fYXxqOM4My+m//jzweHDR6qra7XimZmZwcGrU9Mv8H8gAAh3"
        "bj3CzAAaAJjZso1AIFBeXpZIJAxDrK6svHo167quaZrAgqUqjMe2bduWSCTW19f/XVxyXG/r1oqSkjLXdVdev1lYWHBdF4ghDzUAYENp"
        "m9YaCYhI54EySCiWAcsWBmYyGa11JBLyfSlAuE4WEc08YQCQlJKItOZgKJROO77vB4NBjcB5qBEhDw/t6tZaMivMI2Bi1CxZBi2bQaXT"
        "ac/zYrEYMxManucbZBIRAAKAgZTTilkTkczTyjQsJmRGIYRmNk0TT7b1GAblMauclgwKAJiVbdtSyrW1Nd/3otEoMwcsC5gQBaLI+RIR"
        "LdPI5XIaFABorRGRyFAMWoMQgoG0lv8BgMRo+C9N3ZQAAAAASUVORK5CYII="),
    "71:28":(
        "iVBORw0KGgoAAAANSUhEUgAAACIAAAANCAIAAABD3yt2AAAEHklEQVQ4EQ3BW29UVRQA4LXW3uecnpbpdJjO9EIp7VSKBEgwmhZMBEnU"
        "CBFi9MFnHoz/wUdJvIREn/wX+qC+GH3SxCD1EqEJLbS0WjqlM2U67dzOnLP3Wku+D2/u3W7H3PRdp2LRGiSjICJqrGMfmYiZ0QAzoyFV"
        "BVEAICJFYFVEBADn0yiMVdV7j4giEA5EHe4bwFjsNIzgjd5njThr+8R7PxgMqYhVVGW0wKokgaoyqIB4AGMMeCVAIPWgHgUIxbO15L1Y"
        "a0UECIUQURUYvCMHM1LAC42PW0dpPzskokjDgEyoOmQjAd9O2mEYI1kn3BfvAQeDQWQmVrRGCTppz4TGIqWcetCMBRHBkIAiqlFGYSM0"
        "J6N4qXnrSS5JTNrP0qybhF79wWG/1cqP5PL5nOsz2XC4XGwmPQ+YdLtZoxMbUxorh3FYrVYB1BhjBwdwOJYwSMWLSEABgQI6ZB+omeNR"
        "vHLwxXa+39Ze6nvoJWKhVq/6aA12t4bPnm39tgTHp86/+UZG5A08+vFn8Ahoj5RKlcrs/aUlUAFVaB9MXX87PDLckl5MMYECiIdMNLVM"
        "FV/CKwe3d/OumTaM1djYSDRK/N9Ld8uTE4V87unmVmuvfv7K5Y2danlyArwWIFxfftBqtaaPTf27ujY0EJ07c+bO77+eff8dNxhkAAIa"
        "Y8Dg+5CweOt0VkbxaufLzaFWx7WJJGcGQuDao82dBytzCwulUnFzZaVW3b54+bXDbmesNJW63sa91d2Ha+cXFgOk5T/+RJak2QD0Fz66"
        "2baSAUQYAzADJ9Dz7CxrhUt4tXlreyRrZE0KKIdBqHzvh5+KM3PHKpUwHli9/0/Wab987lwUhL3MbayvP1t9PHlyfv7UC92D1sPlZaNw"
        "6vSLLXXdXBSWRjw9Z0OMFDSDxHNmGGd9CW/sf7JdSJ9yG41AmgZ9/98vdxavXRdre/3+s1q1Xa9NjhzdXFt/ZWHx7vffQbFcmZ/34vq9"
        "pL5dtURjExPVZv305VddFAii8xzSgCAopMzOMFa4jO8efLo53NmFnkMf+kx7ae3OXy+9dVWQnEsb9afN2u74yNGtxxuLixfvfvsNTEyW"
        "ZmdYPTMfbm2DauHEdLO2c/L1S57AsyoZRTCABI7ZWaWZrIjvNT7fLmR1TFLIJOkEIu39gxNTxxWNAXVp4vtJHITP6nvl4ujygxUbhcXx"
        "chBFgcHqk50gMPniaMf1y+MTApR6p2iAEFFJHApbtNOugB/Uv6oV3B50E0gHUC2IMeQ4JQMEaFRAVEBVMSKrin3vwBAiqnJoQkR1AAog"
        "AkQWAAxYBaPAKJ5AAGjc5fDDx18f5mUfk1TTGAHBC3qRDEkRgVhVAQKjghZQBb0KGiJAYxGUBNQJ03NK6tXakFUAiEANq7XkCcY09z9h"
        "hofGy3zLMAAAAABJRU5ErkJggg=="),
}


def real(text):
    return cv2.imdecode(np.frombuffer(base64.b64decode(text),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]


def drawn(text,size=(34,13),back=GREEN,ink=DARK):
    """A clock of a few pixels high, like the one on a small video."""
    big = np.full((size[1]*12,size[0]*12,3),back,np.uint8)
    (width,height),_ = cv2.getTextSize(text,cv2.FONT_HERSHEY_DUPLEX,3,8)
    scale = min(size[0]*12*.8/width*3,size[1]*12*.55/height*3)
    (width,height),_ = cv2.getTextSize(text,cv2.FONT_HERSHEY_DUPLEX,scale,9)
    at = (big.shape[1]-width)//2,(big.shape[0]+height)//2
    cv2.putText(big,text,at,cv2.FONT_HERSHEY_DUPLEX,scale,ink,9,cv2.LINE_AA)
    return cv2.resize(big,size,interpolation=cv2.INTER_AREA)


class ClockShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ClockReader()

    def test_model_is_shipped(self):
        self.assertTrue(MODEL.exists())

    def test_real_cells(self):
        for text,cell in REAL.items():
            with self.subTest(text):
                seconds = self.reader.read(real(cell))[0]
                self.assertEqual(f"{seconds//60:02d}:{seconds%60:02d}",text)
                self.assertEqual(self.reader.read(real(cell),seconds-12)[:2],(seconds,True))

    def test_text_box_ignores_a_strip_of_the_picture_at_the_side(self):
        cell = drawn("58:24",(38,13))
        plain = clock_box(clock_ink(cell))
        cell[:,:1] = (220,30,60)
        self.assertTrue(np.allclose(clock_box(clock_ink(cell)),plain,atol=.6))

    def test_grass_noise_and_empty_cells_are_no_clock(self):
        rng = np.random.default_rng(1)
        cells = [np.full((13,34,3),GREEN,np.uint8),np.zeros((13,34,3),np.uint8),np.zeros((3,3,3),np.uint8)]
        cells += [rng.integers(0,255,(13,34,3),dtype=np.uint8) for _ in range(40)]
        for cell in cells:
            self.assertFalse(self.reader.read(cell)[1])

    def test_missing_model_reads_nothing(self):
        self.assertEqual(ClockReader("tidak_ada.npz").read(drawn("58:24")),(None,False,None))

    def test_known_time_settles_a_doubt_but_does_not_overrule_a_clear_reading(self):
        table = np.full(6000,-20.)
        table[39*60+21],table[59*60+21] = -.5,-.9
        with patch.object(self.reader,"table",side_effect=lambda rgb:table.copy()):
            self.assertEqual(self.reader.read(None)[0],39*60+21)
            self.assertEqual(self.reader.read(None,59*60+10)[:2],(59*60+21,True))
            table[59*60+21] = -9
            self.assertEqual(self.reader.read(None,59*60+10)[:2],(39*60+21,True))


    def test_after_a_long_wait_a_later_time_is_no_surprise(self):
        table = np.full(6000,-20.)
        table[61*60+21],table[67*60+21] = -.5,-.6
        with patch.object(self.reader,"table",side_effect=lambda rgb:table.copy()):
            self.assertEqual(self.reader.read(None,61*60+10,5.)[:2],(61*60+21,True))
            self.assertFalse(self.reader.read(None,61*60+10,60.)[1])        # both are possible by now
            table[61*60+21] = -3.
            self.assertFalse(self.reader.read(None,61*60+10,5.)[1])
            self.assertEqual(self.reader.read(None,61*60+10,60.)[:2],(67*60+21,True))

    def test_doubt_about_the_last_digit_is_no_doubt(self):
        table = np.full(6000,-20.)
        table[52*60+3] = table[52*60+8] = -.7
        with patch.object(self.reader,"table",side_effect=lambda rgb:table.copy()):
            self.assertTrue(self.reader.read(None)[1])
            table[32*60+3] = -.7
            self.assertFalse(self.reader.read(None)[1])


class BoardClockTests(unittest.TestCase):
    CELL = np.zeros((13,34,3),np.uint8)

    def read(self,shape,ocr,last=None,known=0):
        reader = BoardReader("ocr")
        reader.clocks_by_shape = known
        with patch.object(reader.clock,"read",return_value=shape) as by_shape,\
                patch.object(scoreboard_reader,"read_clock",return_value=ocr) as by_ocr:
            return reader.read_time(self.CELL,last),by_shape.called,by_ocr.called

    def test_sure_shape_needs_no_ocr(self):
        self.assertEqual(self.read((3565,True,np.zeros(6000)),"39:25"),("59:25",True,False))

    def test_unknown_digits_go_to_ocr(self):
        self.assertEqual(self.read((None,False,None),"59:25"),("59:25",True,True))

    def test_ocr_must_be_possible_for_the_shape(self):
        table = np.full(6000,-20.)
        table[3565] = -1
        self.assertEqual(self.read((3565,False,table),"59:25")[0],"59:25")
        self.assertIsNone(self.read((3565,False,table),"39:25")[0])
        self.assertIsNone(self.read((3565,False,table),"105:25")[0])

    def test_no_ocr_in_a_replay_once_the_digits_are_known(self):
        self.assertEqual(self.read((None,False,None),"59:25",known=3),(None,True,False))

    def test_ocr_reads_extra_time(self):
        self.assertEqual(self.read((None,False,None),"100:12",99*60+50,known=9),("100:12",False,True))

    def test_whole_board_uses_the_shape(self):
        reader = BoardReader("ocr")
        with patch.object(reader.clock,"read",return_value=(3565,True,None)) as by_shape:
            self.assertEqual(reader.read({"menit":self.CELL},1.,3560),{"menit":"59:25"})
            reader.read({"menit":self.CELL},50.,3300,None,45.)
        self.assertEqual([call[0][1:] for call in by_shape.call_args_list],[(3560,0.),(3300,45.)])


if __name__ == "__main__":
    unittest.main()
