import re
import socket

VALID_STATUSES = {"pending", "resolved"}

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
BLOCKED_EMAIL_DOMAINS = frozenset({
    "example.com",
    "example.org",
    "example.net",
    "test.com",
    "fake.com",
    "invalid.com",
    "exmple.com",
    "localhost",
    "mailinator.com",
    "yopmail.com",
    "tempmail.com",
})


def verify_email_domain_dns(email: str) -> None:
    """Vérifie via DNS que le domaine de l'adresse email existe réellement."""
    domain = email.strip().lower().split("@", 1)[-1]
    try:
        socket.getaddrinfo(domain, None)
    except OSError as exc:
        raise ValueError(f"Domaine email introuvable ou non vérifié : {domain}") from exc


class Customer:
    """Représente un client et sa demande de support."""

    def __init__(
        self,
        id: int,
        name: str,
        email: str,
        message: str,
        status: str = "pending",
    ) -> None:
        """Initialise un objet Customer en validant ses attributs."""
        if not isinstance(id, int) or isinstance(id, bool) or id <= 0:
            raise ValueError(f"Identifiant client invalide : {id}")
        if not name or not name.strip():
            raise ValueError("Le nom du client ne peut pas être vide.")

        cleaned_email = email.strip().lower() if email else ""
        if not EMAIL_REGEX.match(cleaned_email):
            raise ValueError(f"Adresse email invalide : {email}")

        domain = cleaned_email.split("@", 1)[1]
        if domain in BLOCKED_EMAIL_DOMAINS:
            raise ValueError(
                f"Domaine email non autorisé ({domain}) : veuillez saisir une adresse réelle."
            )

        if not message or not message.strip():
            raise ValueError("Le message du client ne peut pas être vide.")
        if status not in VALID_STATUSES:
            raise ValueError(f"Statut invalide : {status}")

        self.id = id
        self.name = name.strip()
        self.email = cleaned_email
        self.message = message.strip()
        self.status = status

    def to_dict(self) -> dict[str, int | str]:
        """Convertit l'instance Customer en dictionnaire sérialisable."""
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "message": self.message,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, int | str]) -> "Customer":
        """Reconstruit une instance Customer à partir d'un dictionnaire."""
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            email=str(data["email"]),
            message=str(data["message"]),
            status=str(data.get("status", "pending")),
        )

    def __repr__(self) -> str:
        """Retourne une représentation textuelle concise pour le débogage."""
        return f"Customer(id={self.id}, name='{self.name}', status='{self.status}')"